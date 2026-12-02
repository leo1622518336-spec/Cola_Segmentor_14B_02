"""Learn non-linear interval probabilities from cross-fitted boundary and span scores with partial labels."""
import argparse
from collections import defaultdict
import pickle
import numpy as np
from common import MODEL, control_threads, save, sha
control_threads()
from marginal_decode import Stage, COSTS, Sentence
from combine import training_key
from evaluate import recount
from train_spans import train_mask
from spans import layout
from sklearn.ensemble import HistGradientBoostingClassifier


def classifier(stage,features,work_balance=False):
    rng=np.random.RandomState(2842)
    xx=[];yy=[];ww=[];works=[];counts=defaultdict(int)
    for i,x in features.items():
        s=stage.axis[i];n=len(s["words"])
        start,end,_=layout(n)
        y=np.array([-1 if y is None else y for y in stage.answers[i]["y"]],np.int8)
        positive,negative=train_mask(y,start,end,n)
        # Informative alternatives near an edge have high span odds in at least one
        # of the three out-of-fold constituent models. Sampling uses only these odds.
        p=np.where(np.maximum.reduce(x[:,:3],axis=1)>-6,.55,.04)
        keep=positive|(negative&(rng.rand(len(x))<p))
        if keep.any():
            xx.append(x[keep]);yy.append(positive[keep]);ww.append(np.where(positive[keep],1.,1./p[keep]))
            if work_balance:
                work=s["work"];works.append(work);counts[work]+=int(positive[keep].sum())
    if work_balance:
        # The reported F1 gives every title equal weight. Temper the inverse gold
        # support so that a five-colon letter cannot dominate an outer fit.
        typical=np.mean(list(counts.values()))
        original=sum(w.sum() for w in ww)
        ww=[w*np.clip((typical+24)/(counts[work]+24),.15,4.) for w,work in zip(ww,works)]
        scale=original/sum(w.sum() for w in ww)
        ww=[w*scale for w in ww]
    X=np.vstack(xx);Y=np.concatenate(yy);weight=np.concatenate(ww)
    clf=HistGradientBoostingClassifier(max_iter=125,max_leaf_nodes=18,learning_rate=.065,l2_regularization=6.,
         min_samples_leaf=85,max_bins=150,early_stopping=False,random_state=2842)
    clf.fit(X,Y,sample_weight=weight)
    return clf,dict(sampled=len(Y),positives=int(Y.sum()),effective_sum=float(weight.sum()))


def outputs(learner,features):
    items=list(features.items())
    for j in range(0,len(items),50):
        part=items[j:j+50]
        xx=np.vstack([x for _,x in part])
        probs=learner.predict_proba(xx)[:,1];cur=0
        for i,x in part:
            yield i,probs[cur:cur+len(x)]
            cur+=len(x)


def run(args):
    stage=Stage(args.families,args.parallel_arms,frame=args.frames,margin=args.path_margins,
                punctuation=args.external_punctuation,experts=args.independent_experts,extras=args.sources,
                edition_calibration=args.edition_calibration,ordered=args.ordered)
    out=MODEL/args.name
    for fold in args.folds:
        d=out/f"fold{fold}"
        if (d/"predictions.npz").is_file():continue
        groups=set(range(4))-{fold};inner={}
        for v in sorted(groups):
            inner.update(stage.extract(training_key(groups-{v}),v,"partial"))
        learner,info=classifier(stage,inner,args.work_balance)
        by=defaultdict(lambda:np.zeros((len(COSTS),3)))
        for i,p in outputs(learner,{i:x for i,x in inner.items() if stage.answers[i]["gold"] is not None}):
            s=stage.axis[i];g=Sentence(s["text"],s["words"]);gold=set(map(tuple,stage.answers[i]["gold"]))
            for k,cuts in enumerate(g.decode(p[:,None]-np.array(COSTS))):
                bounds=[0,*cuts,g.n]
                proposed={(a+1,b) for a,b in zip(bounds,bounds[1:])}
                by[s["work"]][k]+=(len(gold&proposed),len(proposed),len(gold))
        curve=np.mean([2*c[:,0]/(c[:,1]+c[:,2]) for c in by.values()],axis=0)
        cost=COSTS[int(np.argmax(curve))]
        w,b=stage.boundary_cal(training_key(groups))
        experts=[]
        if args.independent_experts:
            from expert_gaps import weights as expert_weights
            experts=expert_weights(training_key(groups),tuple(args.families))
        d.mkdir(parents=True,exist_ok=True)
        tree=d/"probability.pkl";tree.write_bytes(pickle.dumps(learner,protocol=5))
        save(d/"choice.json",dict(train=sorted(groups),cost=cost,weights=[],intercept=0.,decoder="boosted",
             families=args.families,parallel=args.parallel_arms,frame=args.frames,margin=args.path_margins,
             punctuation=args.external_punctuation,experts=experts,sources=args.sources,edition_calibration=args.edition_calibration,work_balance=args.work_balance,ordered=args.ordered,
             calibration=dict(w=w.tolist(),intercept=b),tree=tree.relative_to(MODEL).as_posix(),
             tree_sha256=sha(tree),curve=curve.tolist(),costs=COSTS,**info))
        del inner
        outer=stage.extract(training_key(groups),fold,False);pieces={}
        for i,p in outputs(learner,outer):
            s=stage.axis[i];g=Sentence(s["text"],s["words"])
            (cut,)=g.decode((p-cost)[:,None]);z=np.zeros(g.n-1,bool)
            z[np.asarray(cut,dtype=int)-1]=True;pieces[i]=z
        ix=sorted(pieces);v=[pieces[i] for i in ix]
        np.savez_compressed(d/"predictions.npz",sentence=ix,indptr=np.r_[0,np.cumsum(list(map(len,v)))],cut=np.concatenate(v))
        del outer
        print("locked",fold,cost,info,flush=True)
    sheets=[out/f"fold{f}/predictions.npz" for f in range(4)]
    if all(path.exists() for path in sheets):
        print(recount(sheets,args.name)["clean"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--name",default="boosted_posterior")
    p.add_argument("--families",nargs="+",default=["latin_migne","quantity_migne","phil_migne","grammar"])
    p.add_argument("--parallel-arms",action="store_true");p.add_argument("--frames",action="store_true")
    p.add_argument("--path-margins",action="store_true")
    p.add_argument("--external-punctuation",action="store_true")
    p.add_argument("--independent-experts",action="store_true")
    p.add_argument("--sources",nargs="+",default=[])
    p.add_argument("--edition-calibration",action="store_true")
    p.add_argument("--work-balance",action="store_true")
    p.add_argument("--ordered",action="store_true")
    p.add_argument("--folds",nargs="+",type=int,choices=range(4),default=list(range(4)))
    run(p.parse_args())
