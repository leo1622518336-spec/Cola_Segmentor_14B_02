"""Recount four whole-work prediction sheets without importing a model or its scoring code."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from math import log
from pathlib import Path
from statistics import mean

import numpy as np
from common import BASE, DATA, HISTORY, REPORT, ROOT, read, rows, save, sha, surfaces


def spans(cuts, size):
    edges = [0, *cuts, size]
    assert edges == sorted(set(edges)), edges
    return set(zip([i + 1 for i in edges], edges[1:]))


def ratio(a, b):
    return a / b if b else None


def totals(groups):
    counts = sum(groups.values(), Counter())
    tp, fp, fn = (counts[k] for k in ("cut_tp", "cut_fp", "cut_fn"))
    return dict(works=len(groups), **counts, macro_span_f1=mean(
        2*c["hit"] / (c["reference"] + c["predicted"]) for c in groups.values()),
        micro_span_f1=2*counts["hit"] / (counts["reference"] + counts["predicted"]),
        cut_precision=ratio(tp, tp+fp), cut_recall=ratio(tp, tp+fn), cut_f1=2*tp/(2*tp+fp+fn))


def recount(sheet_paths, output=None, historical=False):
    public, answers = surfaces(), rows(HISTORY / "answers.jsonl")
    folds = read(HISTORY / "folds.json")
    assert len(public) == len(answers) and len(set(s["sid"] for s in public)) == len(public)
    assert {w for f in folds for w in f} == {s["work"] for s in public}
    axis_sha = sha(HISTORY / "hartel.jsonl")
    seal_list = read(BASE / "comparison.lock.json")["fold_sheets"] if historical else {}
    seen, locks = set(), []
    by_view = {k: defaultdict(Counter) for k in ("all", "clean")}
    for fold, path in enumerate(sheet_paths):
        path = Path(path)
        digest = sha(path)
        locks.append(dict(fold=fold, sheet=str(path.relative_to(ROOT).as_posix()), sha256=digest))
        with np.load(path, allow_pickle=False) as z:
            si, ptr, cut = z["sentence"], z["indptr"], z["cut"]
            assert len(ptr) == len(si)+1 and ptr[0] == 0 and ptr[-1] == len(cut)
            assert np.issubdtype(si.dtype, np.integer) and np.issubdtype(ptr.dtype, np.integer)
            assert cut.ndim == 1 and np.isin(cut, [0, 1]).all()
            if historical:
                lock_path = path.with_name("prediction.lock.json")
                lock = read(lock_path)
                assert sha(lock_path) == seal_list[lock_path.relative_to(ROOT).as_posix()]
                assert lock["prediction_sha256"] == digest and lock["axis_sha256"] == axis_sha
                assert lock["fold"] == fold and lock["strict_above"]
                t = lock["threshold"]
                assert np.isfinite(z["logit"]).all() and np.array_equal(z["logit"] > log(t/(1-t)), cut)
                manifest = read(ROOT / lock["training_manifest"])
                assert sha(ROOT / lock["training_manifest"]) == lock["training_manifest_sha256"]
                assert sha(ROOT / lock["model"]) == lock["model_sha256"]
                assert set(manifest["matched_training"]) == {w for f in range(4) if f!=fold for w in folds[f]}
            for j, ix in enumerate(si):
                i = int(ix)
                assert 0 <= i < len(public) and i not in seen
                s, a = public[i], answers[i]
                seen.add(i)
                assert s["fold"] == fold and s["work"] in folds[fold] and a["sid"] == s["sid"]
                n = len(s["words"])
                bits = cut[ptr[j]:ptr[j+1]].astype(bool)
                assert len(bits) == n-1 == len(a["y"])
                counts = Counter()
                for bit, target in zip(bits, a["y"]):
                    if target is None:
                        counts["unknown_gaps"] += 1
                        continue
                    key = ("cut_tp" if bit else "cut_fn") if target else ("cut_fp" if bit else "cut_tn")
                    counts[key] += 1
                if a["gold"] is not None:
                    gold = {tuple(p) for p in a["gold"]}
                    assert None not in a["y"] and gold == spans([p for p, y in enumerate(a["y"],1) if y], n)
                    proposed = spans((np.flatnonzero(bits)+1).tolist(), n)
                    counts.update(complete=1, hit=len(proposed & gold), predicted=len(proposed),
                                  reference=len(gold), sentence_exact=int(proposed == gold))
                by_view["all"][s["work"]].update(counts)
                if not a["reuse"]:
                    by_view["clean"][s["work"]].update(counts)
    assert len(seen) == len(public)
    summary = {name: totals(group) for name, group in by_view.items()}
    for name, (sentences, gold) in {"clean": (1992,9286), "all": (2006,9333)}.items():
        assert (summary[name]["complete"], summary[name]["reference"], summary[name]["works"]) == (sentences,gold,71)
    summary.update(axis_sha256=axis_sha, answers_sha256=sha(HISTORY / "answers.jsonl"), prediction_sheets=locks)
    if output:
        out = REPORT / output
        save(out / "scores.json", summary)
        # The portable sheet includes every sentence, also those without a
        # complete reference. Each boundary is after a one-based source word.
        with (out / "predictions.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for fold, path in enumerate(sheet_paths):
                with np.load(path, allow_pickle=False) as z:
                    ptr = z["indptr"]
                    cut = z["cut"]
                    for j, idx in enumerate(z["sentence"]):
                        s = public[int(idx)]
                        positions = (np.flatnonzero(cut[ptr[j]:ptr[j+1]])+1).tolist()
                        record = dict(sid=s["sid"],work=s["work"],fold=fold,words=len(s["words"]),
                                      cut_after=positions, character_offsets=[s["start"]+s["words"][k][0] for k in positions])
                        stream.write(json.dumps(record,ensure_ascii=False,separators=(",",":"))+"\n")
        with (out / "by_work.tsv").open("w", encoding="utf-8", newline="") as f:
            keys = ["cut_tp","cut_fp","cut_fn","cut_tn","unknown_gaps","complete",
                    "hit","predicted","reference","sentence_exact"]
            writer = csv.writer(f, delimiter="\t")
            writer.writerow(["scope","work","fold",*keys,"exact_span_f1"])
            for scope, group in by_view.items():
                for i, works in enumerate(folds):
                    for w in works:
                        c = group[w]
                        writer.writerow([scope,w,i,*[c[k] for k in keys],2*c["hit"]/(c["predicted"]+c["reference"])])
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sheets", help="Project-relative npz pattern containing {fold}. Omit to recount matched M6.")
    parser.add_argument("--output", default="m6")
    args = parser.parse_args()
    paths = ([ROOT / args.sheets.format(fold=f) for f in range(4)] if args.sheets else
             [BASE / "outer" / str(f) / "M6_matched/fixed/predictions.npz" for f in range(4)])
    result = recount(paths, args.output, historical=not args.sheets)
    for name in ("clean", "all"):
        print(name, result[name])


if __name__ == "__main__":
    main()
