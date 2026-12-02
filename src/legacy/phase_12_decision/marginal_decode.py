"""Stack raw-text whole-span posteriors with only out-of-fold supervision and tile each sentence."""
import argparse
import sys
import pickle
from functools import lru_cache
from pathlib import Path
from common import DATA, HERE, MODEL, ROOT, control_threads, read, save, sha
from combine import Blend,training_key
from evaluate import recount
from span_blend import calibrate
import external_intervals
import numpy as np
from scipy.special import expit,logit
from sklearn.linear_model import LogisticRegression

sys.path.insert(0,str(HERE.parent/"phase_12_prosody"))
from spans import Sentence
PROS=MODEL.parent/"phase_12_prosody"
DIRECT=DATA/"contextual_spans"
COSTS=(.28,.32,.36,.40,.44,.48,.52)
FAMILY=("latin","latin_migne","quantity_migne")


def interval_columns(n,start,end,prior,plain,synt,z,direct):
    length=end-start
    short=length<=18
    direction=np.zeros(len(start),float)
    direction[short]=direct
    zs=np.r_[8.,z,8.]
    return np.column_stack((
        logit(prior.clip(1e-6,1-1e-6)),logit(plain.clip(1e-5,1-1e-5)),
        logit(synt.clip(1e-5,1-1e-5)),direction,short,np.log1p(length),
        (length==1),(length==2),(start==0),(end==n),zs[start].clip(-8,8),zs[end].clip(-8,8))).astype(np.float32)


class Stage:
    def __init__(self, families=FAMILY,parallel=False,fresh=False,document=False,top=False,frame=False,margin=False,punctuation=False,experts=False,extras=(),edition_calibration=False,ordered=False):
        self.families=tuple(families)
        self.blend=Blend(self.families)
        self.axis=self.blend.public
        self.answers=self.blend.answers
        self.syntax=np.load(DATA.parent/"phase_12_prosody/syntax_geometry.npy",mmap_mode="r")
        lengths=np.array([len(s["words"]) for s in self.axis],dtype=np.int64)
        self.offset=np.r_[0,np.cumsum(lengths*(lengths+1)//2)]
        assert self.offset[-1]==len(self.syntax)
        self.parallel=np.load(DATA/"parallel_arms.npy",mmap_mode="r") if parallel else None
        self.fresh=fresh
        self.top=top
        self.frame=frame
        self.margin=margin
        self.experts=experts
        self.extra_sources=tuple(extras)
        self.additional=external_intervals.evidence(self.extra_sources)
        self.edition_calibration=edition_calibration
        self.ordered=ordered
        self.punctuation=None
        if punctuation:
            from punctuation_adapter import archived
            self.punctuation=archived(len(self.axis))
        self.document=None
        if document:
            from common import work_index
            from discourse import descriptions
            self.document={}
            for work,ii in work_index(self.axis).items():
                self.document.update(zip(ii,descriptions([self.axis[k] for k in ii])))

    @lru_cache(None)
    def boundary_cal(self,key):
        return calibrate(self.blend,set(map(int,key)))

    def extract(self,key,fold,only_known):
        groups=set(map(int,key))
        assert fold not in groups
        w,b=self.boundary_cal(key)
        if self.fresh:
            from fresh_adapter import arc_columns,from_archive
            neural=from_archive(key,fold)
        if self.top:
            from top_adapter import interval,stored
            contextual=stored(key,fold)
        if self.frame:
            from frame_spans import features as frame_features,load_rows
            frame_rows=load_rows(key,fold)
        ix,ptr,x,positions=self.blend.design(groups,fold)
        additional=self.additional
        if "copy" in additional:
            import revision_joint
            additional={**additional,"copy":revision_joint.archived(key,fold,ix,ptr)}
        if "revision" in additional:
            import revision_signals
            additional={**additional,"revision":revision_signals.archived(key,fold,ix,ptr)}
        if "prompt" in additional:
            import prompt_signals
            additional={**additional,"prompt":prompt_signals.archived(key,fold,ix,ptr)}
        if "neighbours" in additional:
            import passage_neighbours
            additional={**additional,"neighbours":passage_neighbours.archived(key,fold,ix,ptr)}
        if "cadence" in additional:
            import cadence_teacher
            additional={**additional,"cadence":cadence_teacher.archived(key,fold,ix,ptr)}
        zz=x@w+b
        if self.edition_calibration:
            import edition_consensus
            zz=edition_consensus.transform(x,edition_consensus.archived()[positions],edition_consensus.fit(self.blend,key))
        if self.ordered:
            import ordered_gaps
            from expert_gaps import span as ordered_span
            assert self.families==ordered_gaps.FAMILIES
            ordered=ordered_gaps.stored(key,fold,ix,ptr)
            zz=(1-ordered_gaps.MIX)*zz+ordered_gaps.MIX*ordered[:,-1]
        if self.experts:
            from expert_gaps import weights as expert_weights,score as expert_score,span as expert_span
            per_source=expert_score(x,expert_weights(key,self.families),self.families)
        with np.load(DIRECT/f"predict_{key}_{fold}.npz") as archive:
            assert np.array_equal(ix,archive["sentence"])
            raw=archive["raw"]
            sp=archive["ptr"]
        textmodel=pickle.loads((PROS/f"span_{key}.pkl").read_bytes())
        syntaxmodel=pickle.loads((PROS/f"syntax_span_{key}.pkl").read_bytes())
        def eligible(i):
            if not only_known:
                return True
            a=self.answers[i]
            if a["reuse"]:
                return False
            if only_known=="partial":
                return any(y is not None for y in a["y"])
            return a["gold"] is not None
        positions=[j for j,i in enumerate(ix) if eligible(i)]
        data={}
        for batch in range(0,len(positions),36):
            bucket=positions[batch:batch+36]
            extras=[];features=[];metadata=[]
            for j in bucket:
                i=ix[j];s=self.axis[i];n=len(s["words"])
                u=Sentence(s["text"],s["words"])
                z=zz[ptr[j]:ptr[j+1]]
                base,row,des=u.evidence(z)
                syn=self.syntax[self.offset[i]:self.offset[i+1]]
                extras.append(np.column_stack((des,syn[row])))
                features.append(des)
                metadata.append((int(i),n,u.start,u.end,row,base,z))
            xx=np.vstack(features);xs=np.vstack(extras)
            p0=textmodel.predict_proba(xx)[:,1] if len(xx) else []
            p1=syntaxmodel.predict_proba(xs)[:,1] if len(xs) else []
            cursor=0
            for j,(i,n,start,end,row,prior,z) in zip(bucket,metadata):
                plain=prior.copy();synt=prior.copy()
                plain[row]=p0[cursor:cursor+len(row)];synt[row]=p1[cursor:cursor+len(row)]
                cursor+=len(row)
                data[i]=interval_columns(n,start,end,prior,plain,synt,z,raw[sp[j]:sp[j+1]])
                if self.parallel is not None:
                    data[i]=np.column_stack((data[i],self.parallel[self.offset[i]:self.offset[i+1]]))
                if self.fresh:
                    data[i]=np.column_stack((data[i],arc_columns(start,end,n,*neural[i])))
                if self.top:
                    data[i]=np.column_stack((data[i],interval(start,end,contextual[i])))
                if self.frame:
                    data[i]=np.column_stack((data[i],frame_features(start,end,frame_rows[i])))
                if self.margin:
                    from path_margin import features as path_features
                    data[i]=np.column_stack((data[i],path_features(data[i],start,end,n)))
                if self.punctuation is not None:
                    from punctuation_adapter import features as punct_features
                    data[i]=np.column_stack((data[i],punct_features(self.punctuation[i],start,end)))
                if self.experts:
                    data[i]=np.column_stack((data[i],expert_span(start,end,per_source[ptr[j]:ptr[j+1]])))
                if self.document is not None:
                    from discourse import interactions
                    data[i]=np.column_stack((data[i],interactions(data[i],start,end,n,self.document[i])))
                if additional:
                    data[i]=external_intervals.add(data[i],additional,i,start,end)
                if self.ordered:
                    data[i]=np.column_stack((data[i],ordered_span(start,end,ordered[ptr[j]:ptr[j+1]])))
        return data

    def main(self,name):
        from spans import layout
        out=MODEL/name
        for fold in range(4):
            groups=set(range(4))-{fold}
            inner={}
            for v in sorted(groups):
                key=training_key(groups-{v})
                inner.update(self.extract(key,v,True))
            xx=[];yy=[]
            for i,x in inner.items():
                n=len(self.axis[i]["words"]);start,end,_=layout(n)
                ref=set(map(tuple,self.answers[i]["gold"]))
                labels=np.array([(a+1,b) in ref for a,b in zip(start,end)])
                xx.append(x);yy.append(labels)
            X=np.vstack(xx);Y=np.concatenate(yy)
            # Each outer calibration sees only its own training works.
            clf=LogisticRegression(C=.06,max_iter=250,tol=1e-6).fit(X,Y)
            center=clf.coef_[0];bias=clf.intercept_[0]
            curve={}
            for i,x in inner.items():
                s=self.axis[i];u=Sentence(s["text"],s["words"])
                posterior=expit(x@center+bias)
                choices=u.decode(posterior[:,None]-np.array(COSTS))
                c=curve.setdefault(s["work"],np.zeros((len(COSTS),3)))
                gold=set(map(tuple,self.answers[i]["gold"]))
                for j,cuts in enumerate(choices):
                    edges=[0,*cuts,len(s["words"])]
                    got={(a+1,b) for a,b in zip(edges,edges[1:])}
                    c[j]+=(len(gold&got),len(got),len(gold))
            fvals=np.mean([2*c[:,0]/(c[:,1]+c[:,2]) for c in curve.values()],axis=0)
            chosen=COSTS[int(np.argmax(fvals))]
            d=out/f"fold{fold}"
            w,b=self.boundary_cal(training_key(groups))
            experts=[]
            if self.experts:
                from expert_gaps import weights as expert_weights
                experts=expert_weights(training_key(groups),self.families)
            save(d/"choice.json",dict(train=sorted(groups),cost=chosen,weights=center.tolist(),intercept=float(bias),
                 families=self.families,parallel=self.parallel is not None,fresh=self.fresh,top=self.top,frame=self.frame,
                 margin=self.margin,document=self.document is not None,punctuation=self.punctuation is not None,experts=experts,
                 calibration=dict(w=w.tolist(),intercept=b),
                 curve=fvals.tolist(),costs=COSTS,train_spans=len(Y),positive=int(Y.sum())))
            del xx,yy,X,Y,inner
            outer=self.extract(training_key(groups),fold,False)
            ix=sorted(outer)
            pieces=[]
            for i in ix:
                s=self.axis[i];u=Sentence(s["text"],s["words"])
                scores=expit(outer[i]@center+bias)
                (cuts,)=u.decode((scores-chosen)[:,None])
                bits=np.zeros(len(s["words"])-1,bool);bits[np.asarray(cuts,int)-1]=True
                pieces.append(bits)
            np.savez_compressed(d/"predictions.npz",sentence=ix,indptr=np.r_[0,np.cumsum(list(map(len,pieces)))],
                                cut=np.concatenate(pieces))
            del outer
            print("locked",fold,chosen,flush=True)
        print(recount([out/f"fold{f}/predictions.npz" for f in range(4)],name)["clean"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--families",nargs="+",default=FAMILY)
    p.add_argument("--name",default="span_posterior_ensemble")
    p.add_argument("--parallel-arms",action="store_true")
    p.add_argument("--fresh",action="store_true")
    p.add_argument("--document",action="store_true")
    p.add_argument("--tuned-top",action="store_true")
    p.add_argument("--frames",action="store_true")
    p.add_argument("--path-margins",action="store_true")
    p.add_argument("--external-punctuation",action="store_true")
    p.add_argument("--independent-experts",action="store_true")
    args=p.parse_args()
    Stage(args.families,args.parallel_arms,args.fresh,args.document,args.tuned_top,args.frames,args.path_margins,
          args.external_punctuation,args.independent_experts).main(args.name)
