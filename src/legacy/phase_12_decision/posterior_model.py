"""Fit and apply the complete-span posterior from raw Latin, including on a new work."""
import argparse
import pickle
from statistics import median

from common import MODEL, control_threads, read, save, sha
control_threads()
from marginal_decode import FAMILY, PROS, Stage, interval_columns
from train_spans import WIDTH, candidates, columns, describe
from combine import training_key
from spans import Sentence, layout
from syntax import features as syntax_features, parse
import numpy as np
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression


class RawPosterior:
    def __init__(self, choice):
        key=training_key(choice["train"])
        if len(key)==4:
            plain=MODEL/"lexical_spans/span_0123.pkl"
            syntax=MODEL/"posterior_shared/syntax_span_0123.pkl"
        else:
            plain=PROS/f"span_{key}.pkl"
            syntax=PROS/f"syntax_span_{key}.pkl"
        self.plain=pickle.loads(plain.read_bytes())
        self.syntax=pickle.loads(syntax.read_bytes())
        self.direct=np.load(MODEL/"contextual_spans"/(key+".npy"))
        self.projection=np.random.RandomState(4415).normal(size=(768,WIDTH)).astype(np.float32)/np.sqrt(768)
        self.weight=np.array(choice["weights"])
        self.intercept=choice["intercept"]
        self.cost=choice["cost"]
        self.parallel=choice.get("parallel",False)
        self.fresh=choice.get("fresh",False)
        self.document=choice.get("document",False)
        self.top=choice.get("top",False)
        self.frame=choice.get("frame",False)
        self.margin=choice.get("margin",False)
        self.punctuation=choice.get("punctuation",False)
        self.experts=choice.get("experts",[])
        self.extra_sources=choice.get("sources",[])
        self.edition_calibration=choice.get("edition_calibration",False)
        self.ordered=choice.get("ordered",False)
        self.key=key
        self.conditional=choice.get("decoder")=="conditional"
        self.risk=choice.get("decoder")=="sequence_risk"
        self.tree=None
        if choice.get("decoder")=="boosted":
            source=MODEL/choice["tree"]
            assert sha(source)==choice["tree_sha256"]
            self.tree=pickle.loads(source.read_bytes())

    def decode(self,sentence,z,raw,quantity,marks,parser,document=None,punctuation=None,expert=None,additional=None,index=0,ordered_logits=None,return_scores=False,span_adjust=None):
        text=sentence["text"];axis=sentence["words"];n=len(axis)
        unit=Sentence(text,axis)
        base,row,x=unit.evidence(z)
        geo=syntax_features(parse(parser,text,axis))
        plain=base.copy();tree=base.copy()
        if len(row):
            plain[row]=self.plain.predict_proba(x)[:,1]
            tree[row]=self.syntax.predict_proba(np.column_stack((x,geo[row])))[:,1]
        start,end=candidates(n)
        words,edges=columns(raw,quantity,marks,axis,self.projection)
        direct=describe(words,edges,start,end)@self.direct
        matrix=interval_columns(n,unit.start,unit.end,base,plain,tree,z,direct)
        if self.parallel:
            from parallel_arms import infer
            matrix=np.column_stack((matrix,infer(text,axis)))
        if self.fresh:
            from fresh_adapter import arc_columns, apply
            matrix=np.column_stack((matrix,arc_columns(unit.start,unit.end,n,*apply(sentence,quantity,marks,self.key))))
        if self.top:
            from top_adapter import interval,reader
            z=reader(self.key).predict(text,axis)["logit"]
            matrix=np.column_stack((matrix,interval(unit.start,unit.end,z)))
        if self.frame:
            from frame_spans import features,apply
            matrix=np.column_stack((matrix,features(unit.start,unit.end,apply(sentence,parser,self.key))))
        if self.margin:
            from path_margin import features
            matrix=np.column_stack((matrix,features(matrix,unit.start,unit.end,n)))
        if self.punctuation:
            from punctuation_adapter import features
            matrix=np.column_stack((matrix,features(punctuation,unit.start,unit.end)))
        if self.experts:
            from expert_gaps import span
            matrix=np.column_stack((matrix,span(unit.start,unit.end,expert)))
        if self.document:
            from discourse import interactions
            matrix=np.column_stack((matrix,interactions(matrix,unit.start,unit.end,n,document)))
        if self.extra_sources:
            from external_intervals import add
            matrix=add(matrix,additional,index,unit.start,unit.end)
        if self.ordered:
            from expert_gaps import span
            matrix=np.column_stack((matrix,span(unit.start,unit.end,ordered_logits)))
        if self.risk:
            from sequence_risk import alternatives,marginal
            paths,x,prior=alternatives(unit,matrix,text)
            scores=marginal(paths,x,prior,self.weight,len(unit.start))
        elif self.tree is not None:
            scores=self.tree.predict_proba(matrix)[:,1]
        elif self.conditional:
            from conditional import probabilities
            scores=probabilities(n,matrix,np.r_[self.weight,self.intercept])
        else:
            scores=expit(matrix@self.weight+self.intercept)
        cost=self.cost
        if span_adjust is not None:
            scores,cost=span_adjust(sentence,matrix,scores,cost)
        cuts=unit.decode((scores-cost)[:,None])[0]
        return (cuts,scores) if return_scores else cuts


def fit_syntax():
    from syntax_run import SyntaxExperiment
    from run import CONFIG
    folder=MODEL/"posterior_shared"
    path=folder/"syntax_span_0123.pkl"
    lock=folder/"fit.json"
    if lock.exists() and path.exists() and sha(path)==read(lock)["sha256"]:
        return
    e=SyntaxExperiment()
    xx=[];yy=[]
    for i,(s,a) in enumerate(zip(e.h,e.a)):
        if a["reuse"] or all(y is None for y in a["y"]):
            continue
        unit,tree=e.arcs(i)
        _,row,x=unit.evidence(e.base(i,set(range(4))-{s["fold"]}))
        known,positive=unit.supervised(a["y"])
        keep=known[row]
        if np.any(keep):
            xx.append(np.column_stack((x[keep],tree[row[keep]])))
            yy.append(positive[row[keep]])
    X=np.concatenate(xx);Y=np.concatenate(yy)
    clf=HistGradientBoostingClassifier(**CONFIG).fit(X,Y)
    folder.mkdir(exist_ok=True)
    path.write_bytes(pickle.dumps(clf,protocol=5))
    save(lock,dict(sha256=sha(path),arcs=len(Y),positive=int(Y.sum()),config=CONFIG))


def relock(name):
    folder=MODEL/name
    folds=[read(folder/f"fold{i}/choice.json") for i in range(4)]
    families=folds[0].get("families",FAMILY)
    parallel=folds[0].get("parallel",False)
    fresh=folds[0].get("fresh",False)
    document=folds[0].get("document",False)
    top=folds[0].get("top",False)
    frame=folds[0].get("frame",False)
    margin=folds[0].get("margin",False)
    punct=folds[0].get("punctuation",False)
    experts=bool(folds[0].get("experts",[]))
    sources=folds[0].get("sources",[])
    edition_calibration=folds[0].get("edition_calibration",False)
    work_balance=folds[0].get("work_balance",False)
    ordered=folds[0].get("ordered",False)
    stage=Stage(families,parallel,fresh,document,top,frame,margin,punct,experts,sources,edition_calibration,ordered)
    conditional=folds[0].get("decoder")=="conditional"
    boosted=folds[0].get("decoder")=="boosted"
    risk=folds[0].get("decoder")=="sequence_risk"
    xx=[];yy=[]
    partial={}
    for f in range(4):
        groups=set(range(4))-{f}
        design=stage.extract(training_key(groups),f,"partial" if conditional or boosted else True)
        if conditional or boosted or risk:
            partial.update(design)
            continue
        for i,m in design.items():
            a,b,_=layout(len(stage.axis[i]["words"]))
            ref=set(map(tuple,stage.answers[i]["gold"]))
            xx.append(m);yy.append(np.array([(x+1,y) in ref for x,y in zip(a,b)]))
    if risk:
        from sequence_risk import learn
        coef,unused_cost,info=learn(stage,partial)
        bias=0.
    elif boosted:
        from boosted import classifier
        clf,info=classifier(stage,partial,work_balance)
        tree=folder/"probability_full.pkl";tree.write_bytes(pickle.dumps(clf,protocol=5))
        info.update(tree=tree.relative_to(MODEL).as_posix(),tree_sha256=sha(tree))
        coef=np.array([]);bias=0.
    elif conditional:
        from conditional import fit
        full,info=fit(stage,partial)
        coef=full[:-1];bias=full[-1]
    else:
        X=np.vstack(xx);Y=np.concatenate(yy)
        clf=LogisticRegression(C=.06,max_iter=250,tol=1e-6).fit(X,Y)
        coef=clf.coef_[0];bias=clf.intercept_[0]
        info=dict(train_spans=len(Y),positive=int(Y.sum()))
    w,b=stage.boundary_cal("0123")
    if edition_calibration:
        import edition_consensus
        edition_consensus.fit(stage.blend,"0123")
    expert_cal=[]
    if experts:
        from expert_gaps import weights as expert_weights
        expert_cal=expert_weights("0123",tuple(families))
    fit_syntax()
    save(folder/"deployment_choice.json",dict(train=[0,1,2,3],cost=median([t["cost"] for t in folds]),
         families=families,parallel=parallel,fresh=fresh,document=document,top=top,frame=frame,margin=margin,punctuation=punct,experts=expert_cal,
         calibration=dict(w=w.tolist(),intercept=b),weights=coef.tolist(),sources=sources,edition_calibration=edition_calibration,work_balance=work_balance,ordered=ordered,
         intercept=float(bias),decoder=folds[0].get("decoder","marginal"),**info,
         cost_selection="median of the four inner-selected costs",syntax=read(MODEL/"posterior_shared/fit.json")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name")
    relock(p.parse_args().name)
