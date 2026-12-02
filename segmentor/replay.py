"""Recompute the four held-out sheets from sealed component scores on CPU."""

from functools import lru_cache
from itertools import combinations
from pathlib import Path
import shutil
import tempfile
from unittest.mock import patch

from .files import CONFIG, GROUPS, LOCAL, NAME, ROOT, SOURCES, add_legacy, check_archive, choice_path, read, write


def run(refit=False):
    check_archive(include_local=True)
    add_legacy()
    import boundary_projection as decoder
    from evaluate import recount
    from mT5_pool import pool
    from restorer_signals import archived
    import numpy as np

    @lru_cache(maxsize=64)
    def load_signal(component, key, held, ids, pointers):
        if str(held) in key:
            raise ValueError(f"Group {held} appears in the fitting groups {key}")
        folder = LOCAL / "signals" / component / f"train_{key}"
        file, field = (f"scores_6_{held}.npz", "logit") if component == "discut6" else (f"predict_{held}.npz", "values")
        with np.load(folder / file, allow_pickle=False) as values:
            if not np.array_equal(ids, values["sentence"]) or not np.array_equal(pointers, values["indptr"]):
                raise ValueError(f"Sentence coordinates changed in {folder / file}")
            observed = values[field]
        if observed.shape[0] != pointers[-1] or not np.isfinite(observed).all():
            raise ValueError(f"Invalid gap values in {folder / file}")
        return observed

    restorer = archived()

    def observations(names, key, held, axis):
        if tuple(names) != SOURCES:
            raise ValueError(f"Unexpected signals {names}")
        ids = tuple(i for i, row in enumerate(axis) if row["fold"] == held)
        pointers = tuple(np.r_[0, np.cumsum([len(axis[i]["words"]) - 1 for i in ids])])

        def component(name, train_key):
            return load_signal(name, train_key, held, ids, pointers)

        pairs = [component("dual_editor", "".join(pair)) for pair in combinations(key, 2)]
        mt5 = pool([component("mt5_editor", group) for group in key], component("mt5_editor", key))
        combined = np.column_stack((np.mean(pairs, axis=0), np.concatenate([restorer[i] for i in ids]),
                                    mt5, component("discut6", key)))
        return {i: combined[left:right] for i, left, right in zip(ids, pointers, pointers[1:])}

    out = ROOT / "runs"
    out.mkdir(exist_ok=True)
    run_path = Path(tempfile.mkdtemp(prefix="refit-" if refit else "replay-", dir=out))
    decisions = []
    with patch.dict(decoder.SPEC, {NAME: SOURCES}), patch.object(decoder, "MODEL", run_path), \
            patch.object(decoder, "observations", observations):
        for fold in GROUPS:
            folder = run_path / NAME / f"fold{fold}"
            folder.mkdir(parents=True)
            if not refit:
                shutil.copyfile(choice_path(fold), folder / "choice.json")
            decoder.fit(NAME, fold)
            decisions.append(folder / "predictions.npz")
            fitted, sealed = read(folder / "choice.json"), read(choice_path(fold))
            if fitted["selected"] != sealed["selected"]:
                raise ValueError(f"Fold {fold} selected a different decoding rule")
            with np.load(decisions[-1], allow_pickle=False) as replayed, \
                    np.load(LOCAL / "reference" / f"fold{fold}.npz", allow_pickle=False) as reference:
                if any(not np.array_equal(replayed[k], reference[k]) for k in ("sentence", "indptr", "cut")):
                    raise ValueError(f"Fold {fold} differs from the sealed prediction sheet")
    scores = recount(decisions)
    expected = read(ROOT / "results/archived_scores.json")
    for view in ("clean", "all"):
        if scores[view] != expected[view]:
            raise ValueError(f"Replay metrics differ in the {view} view")
    write(run_path / "scores.json", scores)
    print(f"Four folds match. Scores written to {run_path.relative_to(ROOT) / 'scores.json'}")
    return scores["clean"]
