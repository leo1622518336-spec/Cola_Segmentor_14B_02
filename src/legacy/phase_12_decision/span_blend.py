"""Combine fold-local boundary estimates with a cross-fitted whole-span classifier and path decoding."""
import argparse
import gc
from itertools import combinations
import pickle
import sys
from common import DATA, HERE, HISTORY, MODEL, control_threads, read, save, sha
from combine import Blend, training_key
from evaluate import recount
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
sys.path.insert(0,str(HERE.parent/"phase_12_prosody"))
from spans import Sentence

MIXES=(.45,.75,1.)
COSTS=(.30,.35,.40,.45,.50)
CHOICES=[(m,c) for m in MIXES for c in COSTS]
OLD_MODEL=MODEL.parent/"phase_12_prosody"


def calibrate(blend, groups):
    x,y=[],[]
    for v in sorted(groups):
        _,_,features,pos=blend.design(groups-{v},v)
        valid=blend.y[pos]>=0
        x.append(features[valid])
        y.append(blend.y[pos[valid]])
    x=np.vstack(x).astype(float)
    y=np.concatenate(y)
    center=x.mean(0)
    scale=np.maximum(x.std(0),.001)
    z=np.column_stack(((x-center)/scale,np.ones(len(x))))
    def objective(w):
        logits=z@w
        diff=expit(logits)-y
        grad=diff@z/len(y)
        grad[:-1]+=.001*w[:-1]
        return np.mean(np.logaddexp(0,logits)-y*logits)+.0005*np.square(w[:-1]).sum(),grad
    res=minimize(objective,np.zeros(z.shape[1]),jac=True,method="L-BFGS-B",
                 options=dict(gtol=1e-8,ftol=1e-12,maxiter=300))
    assert res.success,res.message
    weight=res.x[:-1]/scale
    return weight,res.x[-1]-weight@center


def generate(blend,groups,fold,cal,choices,*,validation):
    key=training_key(groups)
    path=OLD_MODEL/f"span_{key}.pkl"
    assert sha(path)==read(path.with_suffix(".json"))["model_sha256"]
    with path.open("rb") as f:
        learner=pickle.load(f)
    ix,ptr,features,_=blend.design(groups,fold)
    z=features@cal[0]+cal[1]
    if validation:
        positions=[j for j,i in enumerate(ix) if blend.answers[i]["gold"] is not None and not blend.answers[i]["reuse"]]
    else:
        positions=list(range(len(ix)))
    for first in range(0,len(positions),32):
        bucket=positions[first:first+32]
        group=[]
        candidates=[]
        for j in bucket:
            i=ix[j]
            s=blend.public[i]
            unit=Sentence(s["text"],s["words"])
            independent,rows,x=unit.evidence(z[ptr[j]:ptr[j+1]])
            group.append((i,unit,independent,rows))
            candidates.append(x)
        x=np.concatenate(candidates)
        predictions=learner.predict_proba(x)[:,1] if len(x) else np.zeros(0)
        cursor=0
        for i,unit,base,rows in group:
            posterior=base.copy()
            posterior[rows]=predictions[cursor:cursor+len(rows)]
            cursor+=len(rows)
            yield int(i),unit.decode(unit.reward(base,posterior,choices))
        assert cursor==len(predictions)


def main(families,name):
    out=MODEL/name
    blend=Blend(families)
    groups_all=set(range(4))
    inner={}
    for p in combinations(range(4),2):
        groups=set(p)
        key=training_key(groups)
        cal=calibrate(blend,groups)
        for fold in sorted(groups_all-groups):
            receipt=out/"selection"/f"train_{key}_valid_{fold}.json"
            if receipt.exists():
                previous=read(receipt)
                if previous["families"]==list(families) and previous["choices"]==list(map(list,CHOICES)) and np.allclose(previous["calibration"]["w"],cal[0]) and np.isclose(previous["calibration"]["intercept"],cal[1]):
                    inner[key,fold]={w:np.asarray(c) for w,c in previous["works"].items()}
                    continue
            counts={}
            for i,all_cuts in generate(blend,groups,fold,cal,CHOICES,validation=True):
                s=blend.public[i]
                c=counts.setdefault(s["work"],np.zeros((len(CHOICES),3),int))
                gold=set(map(tuple,blend.answers[i]["gold"]))
                for j,cuts in enumerate(all_cuts):
                    bounds=[0,*cuts,len(s["words"])]
                    proposed={(a+1,b) for a,b in zip(bounds,bounds[1:])}
                    c[j]+=(len(proposed&gold),len(proposed),len(gold))
            inner[key,fold]=counts
            save(receipt,
                 dict(families=families,choices=CHOICES,works={w:r.tolist() for w,r in counts.items()},
                      calibration=dict(train=sorted(groups),w=cal[0].tolist(),intercept=cal[1])))
        print("inner",key,flush=True)
    for fold in range(4):
        groups=groups_all-{fold}
        values=[]
        for v in sorted(groups):
            for c in inner[training_key(groups-{v}),v].values():
                values.append(2*c[:,0]/(c[:,1]+c[:,2]))
        macro=np.mean(values,axis=0)
        chosen=max(range(len(CHOICES)),key=lambda j:(macro[j],-abs(CHOICES[j][1]-.40)))
        choice=CHOICES[chosen]
        cal=calibrate(blend,groups)
        target=out/f"fold{fold}"
        save(target/"choice.json",dict(fold=fold,train=sorted(groups),inner_macro=float(macro[chosen]),
             choice=choice,calibration=dict(w=cal[0].tolist(),intercept=cal[1]),families=families))
        idx=[]
        cuts=[]
        for i,(cut,) in generate(blend,groups,fold,cal,[choice],validation=False):
            n=len(blend.public[i]["words"])-1
            mask=np.zeros(n,bool)
            mask[np.asarray(cut,dtype=int)-1]=True
            idx.append(i)
            cuts.append(mask)
        np.savez_compressed(target/"predictions.npz",sentence=idx,indptr=np.r_[0,np.cumsum(list(map(len,cuts)))],
                            cut=np.concatenate(cuts))
        print("locked",fold,choice,flush=True)
    summary=recount([out/f"fold{g}/predictions.npz" for g in range(4)],name)
    print(summary["clean"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--families",nargs="+",required=True)
    p.add_argument("--name",required=True)
    args=p.parse_args()
    main(args.families,args.name)
