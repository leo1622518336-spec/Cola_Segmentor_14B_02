"""Fold-local ridge boundary models with independent auxiliary supervision and frozen encoders."""
import argparse
from itertools import combinations
from time import monotonic
from common import (AUX, BASE, DATA, HISTORY, MODEL, ROOT, control_threads, read, rows,
                    save, sha, surfaces, work_index)
control_threads()
import numpy as np
from scipy.linalg import cho_factor, cho_solve

OLD = ROOT / "data/local/phase_11_cyprian_corpus_mix/works"
STRENGTH = 30.0


def targets(public):
    annotations = rows(HISTORY / "answers.jsonl")
    aux_exclude = set(read(AUX / "folds.json")["reused_sentence_or_window_ids"])
    extras = {}
    for w, ix in work_index(public).items():
        if public[ix[0]]["fold"] >= 0:
            continue
        extras[w] = {}
        for r in rows(AUX / "works" / w / "references.jsonl"):
            extras[w].setdefault(r["sid"], []).append((r["left"], r["target"]))
    y = []
    for i, s in enumerate(public):
        sid, n = s["sid"], len(s["words"])-1
        if s["fold"] >= 0:
            a = annotations[i]
            assert a["sid"] == sid and len(a["y"]) == n
            valid = not a["reuse"]
            labels = a["y"]
        else:
            pairs = extras[s["work"]].get(sid, [])
            assert [j for j,_ in pairs] == list(range(1,n+1))
            labels = [v for _,v in pairs]
            valid = sid not in aux_exclude
        y.extend(v if valid and v is not None else -1 for v in labels)
    return np.array(y, dtype=np.int8)


def raw_matrix(work):
    folder = AUX / "works" / work if work.startswith("pseudo") else OLD / work
    f = read(folder / "features.json")
    return np.load(ROOT / f["original_rows"], mmap_mode="r")


def phil_matrix(words, links, ptr):
    # Random projections are seeded and data-independent. Retain both layer
    # representations; the full 192 attention factors retain their own axes.
    rng = np.random.RandomState(12025)
    proj = rng.normal(size=(768,256)).astype(np.float32) / 16
    v = np.concatenate([words[:,j:j+768].astype(np.float32) @ proj for j in (0,768)], axis=1)
    left = np.ones(len(v), dtype=bool)
    left[ptr[1:]-1] = False
    right = np.flatnonzero(left) + 1
    # sqrt permits a linear head to resolve weak but informative links.
    return np.column_stack((v[left], v[right], np.sqrt(np.maximum(0, links)) * 8))


def design(work, sentences, marks, family):
    raw = raw_matrix(work)
    if family=="kernel":
        x=np.load(DATA/"kernel"/(work+".npy"),mmap_mode="r")
    elif family=="lamb":
        modern=np.load(DATA/"lamb"/(work+".npy"),mmap_mode="r")
        x=np.column_stack((modern,raw[:,1536:]))
    elif family == "phil":
        with np.load(DATA / "philberta" / (work + ".npz")) as f:
            assert f["sid"].tolist() == [s["sid"] for s in sentences]
            x = phil_matrix(f["vector"], f["attention"].astype(np.float32), f["word_ptr"])
        x = np.column_stack((x, np.asarray(raw[:,1536:], np.float32)))
    else:
        x = np.array(raw, dtype=np.float32)
    if family == "quantity":
        prosody = np.load(DATA / "quantity" / (work + ".npy"))
        x = np.column_stack((x, prosody))
    if marks is not None:
        # Absence of an aligned edition has its own category. If marks agree
        # with Hartel, the independent source can still alter their weight.
        marker = np.column_stack([(marks == z)*4 for z in range(-1,7)])
        x = np.column_stack((x, marker))
    return np.column_stack((x, np.ones(len(x),np.float32))).astype(np.float32, copy=False)


def group_stats(path, x, y, files):
    if path.exists():
        return
    known = y >= 0
    xx = x[known]
    yy = np.where(y[known]==1, 1., -1.).astype(np.float32)
    # Store uncentered sufficient statistics. Only allowed groups are added
    # at fit time; no held-out mean, variance or label enters a fit.
    xxt = xx.T @ xx
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez(f, gram=xxt, xy=xx.T@yy, n=np.array(len(xx)))
    path.with_suffix(".tmp").replace(path)
    files.append(str(path.name))


def fit(groups, stats, aux_strength,reg=STRENGTH):
    members = list(groups) + ([-1] if aux_strength else [])
    a, b = None, None
    for g in members:
        weight = aux_strength if g == -1 else 1.
        gram, xy = stats[g]
        if a is None:
            a = weight * gram.copy()
            b = weight * xy.copy()
        else:
            a += weight * gram
            b += weight * xy
    a.flat[::len(a)+1] += reg
    return cho_solve(cho_factor(a, lower=True, overwrite_a=True, check_finite=False), b, check_finite=False)


def run(family, use_marks):
    public = surfaces(auxiliary=family!="lamb")
    by = work_index(public)
    ptr = np.r_[0, np.cumsum([len(s["words"])-1 for s in public])]
    y = np.load(DATA/"augmented_training/labels.npy") if family.startswith("aug") else targets(public)
    assert len(y)==ptr[-1]
    marks = np.load(DATA / "migne_codes.npy") if use_marks else None
    name = family + ("_migne" if use_marks else "")
    out = MODEL / name
    store = DATA / name / "stats"
    store.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    tic = monotonic()
    sizes = {}
    files = []
    for work, ix in by.items():
        path = store / (work+".npz")
        assert ix == list(range(ix[0], ix[-1]+1))
        sl = slice(ptr[ix[0]], ptr[ix[-1]+1])
        sizes[work] = int(np.sum(y[sl]>=0))
        if path.exists():
            continue
        x = design(work, [public[i] for i in ix], marks[sl] if use_marks else None, family.removeprefix("aug"))
        group_stats(path, x, y[sl], files)
        if len(files)%15==0:
            print(name, "statistics", len(files), round(monotonic()-tic,1), flush=True)
    stats = {}
    for work, ix in by.items():
        group = public[ix[0]]["fold"]
        with np.load(store/(work+".npz")) as f:
            assert f["n"] == sizes[work]
            if group not in stats:
                stats[group] = (f["gram"].astype(np.float64), f["xy"].astype(np.float64))
            else:
                stats[group][0][:] += f["gram"]
                stats[group][1][:] += f["xy"]
    fits = {}
    for n_groups in (1,2,3,4):
        for groups in combinations(range(4),n_groups):
            key = "".join(map(str,groups))
            # The second candidate admits training on 19 external works
            # after exact 8-word cross-work decontamination.
            if family=="lamb":
                strengths=[30.,180.]
                weights=np.stack([fit(groups,stats,0.,reg=r) for r in strengths],axis=1)
            else:
                strengths=[STRENGTH,STRENGTH]
                weights = np.stack([fit(groups,stats,a) for a in (0,0.65)],axis=1)
            sub = out / ("train_"+key)
            sub.mkdir(parents=True,exist_ok=True)
            np.save(sub / "weights.npy", weights)
            save(sub / "training.json", dict(folds=groups, works={w:sizes[w] for w,ix in by.items()
                 if public[ix[0]]["fold"] in groups}, auxiliary={w:sizes[w] for w,ix in by.items()
                 if public[ix[0]]["fold"]==-1}, auxiliary_weights=[0.,0.] if family=="lamb" else [0.,.65],
                 ridge=strengths))
            if n_groups<4:
                fits[key] = (groups, weights.astype(np.float32))
    all_logits = {}
    for key,(groups,w) in fits.items():
        for fold in range(4):
            if fold not in groups:
                all_logits[key,fold] = []
    for work,ix in by.items():
        fold = public[ix[0]]["fold"]
        if fold<0:
            continue
        sl = slice(ptr[ix[0]],ptr[ix[-1]+1])
        x = design(work,[public[i] for i in ix],marks[sl] if use_marks else None,family.removeprefix("aug"))
        for key,(groups,w) in fits.items():
            if fold not in groups:
                all_logits[key,fold].append(x @ w)
    for (key,fold), parts in all_logits.items():
        si = np.array([i for i,s in enumerate(public) if s["fold"]==fold])
        z = np.vstack(parts)
        p = np.r_[0,(ptr[si+1]-ptr[si]).cumsum()]
        assert len(z)==p[-1]
        np.savez_compressed(out / ("train_"+key) / f"predict_{fold}.npz",sentence=si,indptr=p,value=z)
    save(out/"manifest.json",dict(family=family,edition=use_marks,dimension=stats[0][0].shape[0],
         program_sha256=sha(__import__("pathlib").Path(__file__)), seconds=monotonic()-tic, train_rows=sizes,
         treatment=("71 works; two ridge strengths 30 and 180" if family=="lamb"
                    else "0.0 and 0.65 auxiliary squared loss; -1/+1 targets; regularization 30")))
    print(name, "done", round(monotonic()-tic,1), flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--family",choices=["latin","phil","quantity","lamb","kernel","auglatin","augphil","augquantity"],required=True)
    p.add_argument("--migne",action="store_true")
    args=p.parse_args()
    run(args.family,args.migne)
