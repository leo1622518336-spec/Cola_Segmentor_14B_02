"""Project estimated colon probabilities onto the set of valid complete-sentence marginals."""
from functools import lru_cache
import sys
from common import DATA,HERE,MODEL,control_threads,read,save,sha,surfaces
control_threads()
import numpy as np
from scipy.linalg import solve
sys.path.insert(1,str(HERE.parent/"phase_12_prosody"))
from spans import layout

PARENT="witness_boosted"
METHODS={"coherent_witness":False,"coherent_work":True}
ARCHIVE=DATA.parent/"phase_12_context/multiencoder_spans/witness_boosted"


def project(p,n):
    # A coherent vector is a nonnegative unit flow from 0 to n. The convex
    # objective is generalized KL(q || p). Its dual has n unpinned node
    # potentials and an undirected weighted graph Laplacian as its Hessian.
    if n==1:return np.ones(1)
    starts,ends,_=layout(n)
    p=np.asarray(p,float)
    if len(p)!=len(starts) or not np.isfinite(p).all() or not np.all((p>=0)&(p<=1)):
        raise ValueError("Invalid unconstrained colon probabilities")
    p=np.maximum(p,1e-10)
    phi=np.zeros(n+1)
    for _ in range(90):
        q=p*np.exp(phi[starts]-phi[ends])
        outgoing=np.bincount(starts,q,minlength=n+1);incoming=np.bincount(ends,q,minlength=n+1)
        gradient=(outgoing-incoming)[:-1];gradient[0]-=1
        if np.max(np.abs(gradient))<1e-7:
            return q
        H=np.diag(outgoing+incoming)
        H[starts,ends]=-q;H[ends,starts]=-q
        step=np.r_[solve(H[:-1,:-1],gradient,assume_a="pos",check_finite=False),0.]
        delta=step[ends]-step[starts]
        alpha=min(1.,4./max(4.,np.max(np.abs(delta))))
        initial=q.sum()-phi[0];slope=gradient@step[:-1]
        while alpha>1e-8:
            value=(q*np.exp(alpha*delta)).sum()-phi[0]+alpha*step[0]
            if value<=initial-.0001*alpha*slope+1e-14:
                break
            alpha*=.5
        phi-=alpha*step
    raise ArithmeticError("Marginal projection failed to converge")


def path(q,n,cost):
    _,_,ptr=layout(n)
    best=np.zeros(n+1);back=np.zeros(n+1,int)
    for end in range(1,n+1):
        scores=best[:end]+q[ptr[end-1]:ptr[end]]-cost
        j=int(np.argmax(scores));back[end]=j;best[end]=scores[j]
    pos=n;indices=[];cuts=[]
    while pos:
        prev=back[pos];indices.append(ptr[pos-1]+prev)
        if prev:cuts.append(int(prev))
        pos=prev
    return cuts[::-1],float(q[indices].sum()),len(indices)


def decode_work(q,lengths,cost,work_risk):
    if work_risk:
        # Optimize the ratio of expected counts over every sentence supplied,
        # including those which do not carry any evaluation reference.
        gold=sum(p.sum() for p in q)
        ratio=cost
        for _ in range(24):
            paths=[path(p,n,ratio) for p,n in zip(q,lengths)]
            update=sum(h for _,h,k in paths)/(gold+sum(k for _,h,k in paths))
            if abs(update-ratio)<1e-9:break
            ratio=update
        cost=.5*(cost+update)
    return [path(p,n,cost)[0] for p,n in zip(q,lengths)],float(cost)


def fold_recipe(name,fold):
    return MODEL/name/("deployment_choice.json" if fold is None else f"fold{fold}/choice.json")


def fresh(text,name,fold,roman):
    from predict import predictions
    recipe=read(fold_recipe(name,fold))
    parent=MODEL/PARENT/("deployment_choice.json" if fold is None else f"fold{fold}/choice.json")
    assert recipe["parent"]==PARENT and recipe["parent_choice_sha256"]==sha(parent)
    records=list(predictions(text,PARENT,fold,roman,arc_scores=True))
    if not records:return
    ns=[len(row["words"]) for row in records]
    q=[project(row.pop("_arc",np.ones(1)).astype(np.float32),n) for n,row in zip(ns,records)]
    cuts,_=decode_work(q,ns,read(parent)["cost"],recipe["work_risk"])
    for row,cut in zip(records,cuts):
        offsets=[0,*[row["words"][k][0] for k in cut],len(row["text"])]
        row.update(cut_after=cut,segments=[row["text"][a:b] for a,b in zip(offsets,offsets[1:])])
        yield row


def run():
    from evaluate import recount
    public=surfaces()
    for fold in range(4):
        a=ARCHIVE/f"fold{fold}.npz";lock=read(a.with_suffix(".json"))
        parent=MODEL/PARENT/f"fold{fold}/choice.json"
        assert lock["all_decodes_identical"] and lock["arc_sha256"]==sha(a) and lock["choice_sha256"]==sha(parent)
        cost=read(parent)["cost"]
        with np.load(a) as archive:
            ids=archive["sentence"];ptr=archive["indptr"];p=archive["posterior"]
        lengths=np.array([len(public[i]["words"]) for i in ids])
        q=[project(p[a:b],int(n)) for a,b,n in zip(ptr,ptr[1:],lengths)]
        works={}
        for pos,i in enumerate(ids):
            assert public[i]["fold"]==fold
            works.setdefault(public[i]["work"],[]).append(pos)
        for name,risk in METHODS.items():
            folder=MODEL/name
            save(folder/"coherence.json",dict(source=PARENT,work_risk=risk))
            cuts=[None]*len(ids);costs={}
            for w,ii in works.items():
                selected,c=decode_work([q[j] for j in ii],lengths[ii],cost,risk)
                costs[w]=c
                for j,edges in zip(ii,selected):
                    u=np.zeros(lengths[j]-1,bool);u[np.asarray(edges,int)-1]=True;cuts[j]=u
            choice=fold_recipe(name,fold)
            save(choice,dict(parent=PARENT,parent_choice_sha256=sha(parent),fold=fold,work_risk=risk,
                 observed_raw_costs=costs,training_cost=cost,arc_sheet_sha256=lock["arc_sha256"]))
            np.savez_compressed(choice.parent/"predictions.npz",sentence=ids,
                indptr=np.r_[0,np.cumsum(list(map(len,cuts)))],cut=np.concatenate(cuts))
        print("projected",fold,len(ids),len(p),flush=True)
    for name,risk in METHODS.items():
        full=MODEL/PARENT/"deployment_choice.json"
        save(fold_recipe(name,None),dict(parent=PARENT,parent_choice_sha256=sha(full),fold=None,work_risk=risk))
        result=recount([MODEL/name/f"fold{f}/predictions.npz" for f in range(4)],name)
        print(name,result["clean"]["macro_span_f1"],result["clean"]["hit"],flush=True)


if __name__=="__main__":
    run()
