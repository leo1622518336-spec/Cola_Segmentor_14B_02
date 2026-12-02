"""Fit whole-span predictions on disjoint works using categorical gaps and neural segmentation energies."""
import argparse
import gc
import pickle
import sys

from common import MODEL, control_threads, read, save, sha
control_threads()
import numpy as np
from scipy.special import expit

from boosted import classifier, outputs
from evaluate import recount
from marginal_decode import Stage
from neural_fusion import BRANCH, CODE, config

PARENT = "ordered_posterior"
MODES = {"ordered_neural": "refit", "partition_neural": "partition", "analogy_partition": "partition",
         "prompt_partition":"partition","revision_partition":"partition"}
PARENTS = {"analogy_partition":"analogy_posterior","prompt_partition":"prompt_posterior",
           "revision_partition":"revision_posterior"}
ALTERNATIVE_WIDTH = 6


def alternatives(energy, posterior, n):
    """Conditional odds for inserting one cut or merging with its adjacent span in the neural CRF."""
    from lattice import coords
    start, end = coords(n)
    shape = (n + 1, n + 1)
    value = np.zeros(shape, dtype=np.float64)
    value[start, end] = energy
    prob = np.zeros(shape, dtype=np.float64)
    prob[start, end] = posterior
    split = np.full(shape, -np.inf)
    total = np.full(shape, -np.inf)
    position = np.zeros(shape, dtype=np.int32)
    merge_left = np.zeros(shape)
    merge_right = np.zeros(shape)
    for k in range(1, n):
        block = (slice(None, k), slice(k + 1, None))
        # Keeping both endpoints fixed cancels the forward and backward factors.
        # Each remaining term replaces the original span by its two adjacent children.
        delta = value[:k, k, None] + value[k, k+1:] - value[block]
        position[block] = np.where(delta > split[block], k, position[block])
        split[block] = np.maximum(split[block], delta)
        total[block] = np.logaddexp(total[block], delta)
        # Conditional on visiting k, left and right spans are independent. Integrate
        # the two-way merge probability over the possible immediate neighbours.
        right = prob[k, k+1:]
        left = prob[:k, k]
        merge = expit(-delta)
        merge_right[:k, k] = merge @ (right / max(1e-30, right.sum()))
        merge_left[k, k+1:] = (left / max(1e-30, left.sum())) @ merge
    maximum = split[start, end]
    summed = total[start, end]
    where = np.divide(position[start, end] - start, end - start)
    can_split = end - start > 1
    share = np.zeros(len(end))
    share[can_split] = np.exp(maximum[can_split] - summed[can_split])
    return np.column_stack((np.clip(maximum, -25, 25), np.clip(summed, -25, 25),
                            np.where(can_split, where, 0.), share,
                            merge_left[start, end], merge_right[start, end])).astype(np.float32)


def load_sources():
    if str(CODE) not in sys.path:
        sys.path.insert(1, str(CODE))
    import lattice
    import refit
    import selection
    return lattice, refit, selection


def extract(stage, key, held, selection_mode, epoch):
    _, refit, sel = load_sources()
    result = stage.extract(key, held, selection_mode)
    archive = sel.open_scores(sel.score_archive(key, epoch, held))
    lookup = {sid: j for j, sid in enumerate(archive["sentence"])}
    for sid, base in result.items():
        j = lookup[sid]
        first, last = archive["indptr"][j:j+2]
        energy, prob = archive["energy"][first:last], archive["posterior"][first:last]
        n = len(stage.axis[sid]["words"])
        result[sid] = np.column_stack((base, refit.columns(energy, prob, n), alternatives(energy, prob, n)))
    return result


def variant(data, name):
    if MODES[name] == "partition":
        return data
    return {i: x[:, :-ALTERNATIVE_WIDTH] for i, x in data.items()}


def build(fold, names=("ordered_neural","partition_neural")):
    parents={PARENTS.get(name,PARENT) for name in names}
    if len(parents)>1:
        for parent in sorted(parents):
            build(fold,tuple(name for name in names if PARENTS.get(name,PARENT)==parent))
        return
    parent_name=parents.pop()
    lattice, refit, sel = load_sources()
    local = {name: config(MODEL/name, fold) for name in names}
    pending = [name for name in names if not (local[name] if fold is None else local[name].with_name("predictions.npz")).exists()]
    if not pending:
        return
    parent_choice = config(MODEL/parent_name, fold)
    if fold is None and not parent_choice.exists():
        from posterior_model import relock
        relock(parent_name)
    base = read(parent_choice)
    groups = list(base["train"])
    stage = Stage(base["families"], base["parallel"], frame=base["frame"], margin=base["margin"],
                  punctuation=base["punctuation"], experts=bool(base["experts"]), extras=base["sources"],
                  ordered=base["ordered"])
    key = "".join(map(str, groups))
    neural_path = BRANCH/("full" if fold is None else f"fold{fold}")/"choice.json"
    net_choice = read(neural_path)
    assert groups == net_choice["trained"] and net_choice["epoch"] in (3, 6)
    epoch = net_choice["epoch"]
    network = BRANCH/("train_"+key)/f"epoch_{epoch}.pt"
    to_train = [name for name in pending if not local[name].is_file()]
    if to_train:
        inner, receipts = {}, {}
        for held in groups:
            fitted = "".join(str(v) for v in groups if v != held)
            inner.update(extract(stage, fitted, held, "partial", epoch))
            receipts[held] = sha(sel.score_archive(fitted, epoch, held))
        for name in to_train:
            matrix = variant(inner, name)
            learner, count = classifier(stage, matrix)
            cost, curve = refit.select_cost(learner, matrix, stage)
            mode = MODES[name]
            tree = local[name].with_name("probability.pkl")
            tree.parent.mkdir(parents=True, exist_ok=True)
            tmp = tree.with_suffix(".partial.pkl")
            tmp.write_bytes(pickle.dumps(learner, protocol=5))
            tmp.replace(tree)
            save(local[name], dict(mode=mode, parent=parent_name, groups=groups, epoch=epoch, cost=cost, cost_curve=curve,
                                   center=net_choice["posterior_center"], network=network.relative_to(MODEL.parent).as_posix(),
                                   network_sha256=sha(network), neural_choice_sha256=sha(neural_path),
                                   tree=tree.relative_to(MODEL.parent).as_posix(), tree_sha256=sha(tree),
                                   parent_sha256=sha(parent_choice), inner_neural=receipts, **count))
            save(MODEL/name/"multiencoder.json", dict(mode=mode, parent=parent_name))
            del learner, matrix
        del inner
        gc.collect()
    if fold is None:
        return
    outer = extract(stage, key, fold, False, epoch)
    for name in pending:
        spec = read(local[name])
        tree = MODEL.parent/spec["tree"]
        assert sha(tree) == spec["tree_sha256"]
        learner = pickle.loads(tree.read_bytes())
        pieces = {}
        for i, p in outputs(learner, variant(outer, name)):
            n = len(stage.axis[i]["words"])
            cuts = lattice.decode(p - spec["cost"], n)
            bits = np.zeros(n-1, bool)
            bits[np.asarray(cuts, int)-1] = True
            pieces[i] = bits
        ids = sorted(pieces)
        values = [pieces[i] for i in ids]
        dest = local[name].with_name("predictions.npz")
        tmp = dest.with_suffix(".partial.npz")
        np.savez_compressed(tmp, sentence=ids, indptr=np.r_[0, np.cumsum(list(map(len, values)))], cut=np.concatenate(values))
        tmp.replace(dest)
        print("locked", name, fold, spec["cost"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folds", nargs="*", default=["0", "1", "2", "3", "full"])
    parser.add_argument("--names", nargs="+",choices=MODES,default=["ordered_neural","partition_neural"])
    args = parser.parse_args()
    for split in args.folds:
        build(None if split == "full" else int(split),args.names)
        gc.collect()
        for name in args.names:
            sheets = [MODEL/name/f"fold{f}/predictions.npz" for f in range(4)]
            if all(s.is_file() for s in sheets):
                result = recount(sheets, name)["clean"]
                print(name, result["macro_span_f1"], result["hit"], result["predicted"], flush=True)
