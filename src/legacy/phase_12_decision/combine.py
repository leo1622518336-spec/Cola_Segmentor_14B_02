"""Nested calibration of trained heads and decoding on the locked Hartel axes."""
import argparse
from itertools import combinations
import json
from pathlib import Path
from common import BASE, DATA, HISTORY, MODEL, ROOT, control_threads, read, rows, save, sha, surfaces
control_threads()
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from evaluate import recount


def training_key(groups):
    return "".join(map(str,sorted(groups)))


class Blend:
    def __init__(self, families):
        self.families = families
        self.public = surfaces()
        self.answers = rows(HISTORY / "answers.jsonl")
        self.ptr = np.r_[0, np.cumsum([len(x["words"])-1 for x in self.public])]
        self.folds = np.array([s["fold"] for s in self.public])
        self.y = np.array([v if v is not None and not a["reuse"] else -1 for a in self.answers for v in a["y"]])
        source = DATA.parent / "phase_12_prosody/matched_logits.npz"
        with np.load(source) as f:
            assert np.array_equal(f["starts"], self.ptr)
            self.matched = {k:f[k] for k in f.files if k!="starts"}

    def design(self, groups, fold):
        key = training_key(groups)
        assert fold not in groups
        ix = np.flatnonzero(self.folds==fold)
        n = np.diff(self.ptr)[ix]
        ptr = np.r_[0,n.cumsum()]
        target_pos = np.concatenate([np.arange(self.ptr[i],self.ptr[i+1]) for i in ix])
        columns = [self.matched[key][target_pos,None]]
        for family in self.families:
            if family=="context":
                path = MODEL.parent/"phase_12_context"/("train_"+key)/f"predict_{fold}.npz"
            else:
                path = MODEL/family/("train_"+key)/f"predict_{fold}.npz"
            with np.load(path) as f:
                assert np.array_equal(f["sentence"],ix) and np.array_equal(f["indptr"],ptr)
                if family=="context":
                    z = f["logit"]
                    columns.append(z.reshape(-1,1))
                else:
                    columns.append(f["value"])
        return ix, ptr, np.column_stack(columns), target_pos

    def calibration(self, groups):
        inner = [self.design(groups-{v},v) for v in sorted(groups)]
        x = np.concatenate([entry[2] for entry in inner]).astype(float)
        ys = np.concatenate([self.y[entry[3]] for entry in inner])
        use = ys>=0
        xx, y = x[use], ys[use]
        center, scale = xx.mean(0), np.maximum(xx.std(0),.001)
        zz = np.column_stack(((xx-center)/scale,np.ones(len(xx))))

        def objective(w):
            z = zz @ w
            lam = 0.001
            v = np.mean(np.logaddexp(0,z)-y*z)+0.5*lam*np.square(w[:-1]).sum()
            grad = (expit(z)-y) @ zz / len(y)
            grad[:-1] += lam*w[:-1]
            return v, grad

        result = minimize(objective, np.zeros(zz.shape[1]), jac=True, method="L-BFGS-B",
                          options={"ftol":1e-12, "gtol":1e-8, "maxiter":300})
        assert result.success, result.message
        coef = result.x[:-1]/scale
        bias = result.x[-1] - center@coef
        thresholds = np.arange(-12,13)/10
        fvalues = []
        for t in thresholds:
            counts = {}
            for ix,ptr,features,_ in inner:
                cut = features@coef+bias>t
                for j,i in enumerate(ix):
                    a = self.answers[i]
                    if a["reuse"] or a["gold"] is None:
                        continue
                    n = len(self.public[i]["words"])
                    ends = [0, *(np.flatnonzero(cut[ptr[j]:ptr[j+1]])+1), n]
                    pred = set(zip((k+1 for k in ends),ends[1:]))
                    gold = set(map(tuple,a["gold"]))
                    c = counts.setdefault(self.public[i]["work"], [0,0])
                    c[0] += len(pred&gold)
                    c[1] += len(pred)+len(gold)
            fvalues.append(np.mean([2*h/d for h,d in counts.values()]))
        j = max(range(len(fvalues)),key=lambda j:(fvalues[j],-abs(thresholds[j])))
        return dict(coefficients=coef.tolist(), intercept=float(bias), threshold=float(thresholds[j]),
                    inner_macro=float(fvalues[j]), n_train=len(y), groups=sorted(groups), families=self.families)

    def main(self, name):
        out = MODEL / name
        for fold in range(4):
            groups = set(range(4))-{fold}
            cal = self.calibration(groups)
            folder = out / f"fold{fold}"
            save(folder/"calibration.json",cal)
            ix, ptr, features, _ = self.design(groups,fold)
            z = features @ np.array(cal["coefficients"]) + cal["intercept"]
            np.savez_compressed(folder/"predictions.npz",sentence=ix,indptr=ptr,logit=z,cut=z>cal["threshold"])
        save(out/"deployment_calibration.json", self.calibration(set(range(4))))
        result = recount([out/f"fold{fold}/predictions.npz" for fold in range(4)], name)
        for scope in ("clean","all"):
            print(scope, result[scope], flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--families",nargs="+",required=True)
    p.add_argument("--name",required=True)
    args = p.parse_args()
    Blend(args.families).main(args.name)
