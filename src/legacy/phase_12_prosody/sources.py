"""Rebuild a flat word-gap axis and project only requested whole-work M6 heads."""
from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Sequence
from functools import cached_property
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "2"

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT / "data/local" / HERE.name
MODELS = ROOT / "checkpoints" / HERE.name
REPORT = ROOT / "results" / HERE.name
OLD = DATA.parent / "phase_11_small_model_colometry"
SOURCES = DATA.parent / "phase_11_cyprian_corpus_mix/works"
CONTROLS = MODELS.parent / "phase_11_small_model_colometry/controls"
GROUPS = set(range(4))


class _FoldWorks(Sequence):
    """Read training work membership only when a training caller uses it."""

    @cached_property
    def values(self):
        value = json.loads((OLD / "folds.json").read_text(encoding="utf-8"))
        assert len(value) == len(GROUPS), "The fixed four-fold protocol changed"
        return value

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        return self.values[index]


FOLDS = _FoldWorks()


def read(path):
    return json.loads(path.read_bytes())


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def load_axis():
    hartel = rows(OLD / "hartel.jsonl")
    answers = rows(OLD / "answers.jsonl")
    assert len(hartel) == len(answers) and all(r["sid"] == a["sid"] and r["work"] in FOLDS[r["fold"]] and
                                               len(r["words"]) == len(a["y"]) + 1 for r, a in zip(hartel, answers))
    starts = np.r_[0, np.cumsum([len(r["words"]) - 1 for r in hartel], dtype=np.int64)]
    return hartel, answers, starts


def key(groups):
    return "".join(str(x) for x in sorted(groups))


def single_head(works, hartel, answers, starts, mats):
    mask_by_work = {}
    labels_by_work = {}
    for w in works:
        vals = [(-1 if a["reuse"] or y is None else y)
                for r, a in zip(hartel, answers) if r["work"] == w for y in a["y"]]
        values = np.asarray(vals, dtype=np.int8)
        mask_by_work[w] = values >= 0
        labels_by_work[w] = values[values >= 0]
    labels = np.concatenate([labels_by_work[w] for w in works]).astype(np.float32)
    mat = np.empty((len(labels), 1686), dtype=np.float32)
    cursor = 0
    for w in works:
        sel = mask_by_work[w]
        file = np.load(mats[w], mmap_mode="r")
        for lower in range(0, len(file), 256):
            block = file[lower:lower + 256][sel[lower:lower + 256]]
            mat[cursor:cursor + len(block)] = block
            cursor += len(block)
    assert cursor == len(labels)

    def objective(parameters):
        theta = parameters[:-1].astype(np.float32)
        z = mat @ theta + np.float32(parameters[-1])
        loss = np.mean(np.logaddexp(0., z) - labels * z, dtype=np.float64) + .005 * np.dot(theta, theta)
        residual = expit(z) - labels
        grad = np.r_[mat.T @ residual / len(labels) + .01 * theta, residual.mean()]
        return loss, grad.astype(np.float64)

    result = minimize(objective, np.zeros(mat.shape[1] + 1), jac=True, method="L-BFGS-B",
                      options=dict(maxiter=230, maxcor=14, ftol=3e-10, gtol=1e-6))
    precision = "float32 features"
    if not result.success:
        # Recover deterministically if single-precision residuals cannot certify
        # another line-search step. All observations still come from this group.
        precision = "float32 then float64 line-search refinement"
        mat = mat.astype(np.float64)

        def refine(parameters):
            w = parameters[:-1]
            z = mat @ w + parameters[-1]
            residual = expit(z) - labels
            loss = np.mean(np.logaddexp(0., z) - labels * z) + .005 * np.dot(w, w)
            return loss, np.r_[mat.T @ residual / len(labels) + .01 * w, residual.mean()]

        result = minimize(refine, result.x, jac=True, method="L-BFGS-B",
                          options=dict(maxiter=250, maxcor=14, ftol=1e-11, gtol=1e-6))
        if not result.success:
            raise RuntimeError(result.message)
    return result.x, dict(loss=float(result.fun), max_gradient=float(abs(result.jac).max()), n=len(labels),
                          iters=result.nit, objective="unweighted mean logistic loss + 0.005 ||w||^2",
                          work_ids=works, reuse_excluded=True, precision=precision)


def prepare():
    DATA.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    hartel, answers, starts = load_axis()
    works = list(dict.fromkeys(r["work"] for r in hartel))
    info = {w: read(SOURCES / w / "features.json") for w in works}
    mats = {w: ROOT / info[w]["original_rows"] for w in works}
    weights = {}
    for i in sorted(GROUPS):
        path = MODELS / f"m6_single_{i}.npy"
        if not path.exists():
            theta, stats = single_head(FOLDS[i], hartel, answers, starts, mats)
            np.save(path, theta)
            write(MODELS / f"m6_single_{i}.json", stats)
            print("single-fold M6", i, stats["n"], stats["iters"], flush=True)
        weights[str(i)] = path
    for path in sorted(CONTROLS.glob("train_*/matched.npy")):
        manifest = read(path.with_name("done.json"))
        groups = manifest["groups"]
        assert path.parent.name == "train_" + key(groups) and digest(path) == manifest["files"]["matched.npy"]
        assert sorted(manifest["matched_training"]) == sorted(w for i in groups for w in FOLDS[i])
        weights[key(groups)] = path
    heads = np.column_stack([np.load(p) for p in weights.values()])
    logits = np.empty((starts[-1], len(weights)), np.float32)
    checks = {}
    for w in works:
        ids = [i for i, r in enumerate(hartel) if r["work"] == w]
        first, stop = ids[0], ids[-1] + 1
        assert ids == list(range(first, stop))
        coords = slice(starts[first], starts[stop])
        folder = mats[w]
        checks[w] = digest(folder)
        assert checks[w] == info[w]["rows_sha256"]
        data = np.load(folder, mmap_mode="r")
        assert data.shape == (starts[stop] - starts[first], heads.shape[0] - 1)
        for j in range(0, len(data), 256):
            chunk = data[j:j+256] @ heads[:-1] + heads[-1]
            logits[coords][j:j+len(chunk)] = chunk
    np.savez(DATA / "matched_logits.npz", **dict(zip(weights, logits.T)), starts=starts)
    write(DATA / "source_lock.json", dict(hartel=digest(OLD / "hartel.jsonl"), answers=digest(OLD / "answers.jsonl"),
          folds=digest(OLD / "folds.json"), reuse=digest(OLD / "reuse.json"), features=checks, heads={
              k: {"path": p.relative_to(ROOT).as_posix(), "sha256": digest(p)} for k,p in weights.items()},
          logits=digest(DATA / "matched_logits.npz"), gap_count=int(starts[-1]),
          coordinate="Hartel sentence order; one row for each pair of successive source words"))
    print("M6 projected", len(hartel), len(logits), sorted(weights), flush=True)


if __name__ == "__main__":
    with threadpool_limits(2):
        prepare()
