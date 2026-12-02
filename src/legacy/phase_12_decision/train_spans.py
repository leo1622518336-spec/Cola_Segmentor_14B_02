"""Train a direct classifier of complete spans in independently encoded prose."""
from __future__ import annotations
import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import sys
from common import DATA, HERE, HISTORY, MODEL, ROOT, control_threads, rows, save, sha, surfaces, work_index
control_threads()
import numpy as np
from scipy.special import expit, logit
from ridge import raw_matrix, targets
from combine import training_key
from evaluate import recount
sys.path.insert(0,str(HERE.parent/"phase_12_prosody"))
from spans import Sentence

KMAX=18
WIDTH=72
RIDGE=95.
MIXES=(.40,.65,.85)
COSTS=(.30,.36,.42,.48)
CHOICES=[(m,c) for m in MIXES for c in COSTS]
OUT=MODEL/"contextual_spans"
CACHE=DATA/"contextual_spans"
FAMILIES=("latin","latin_migne","quantity_migne")


def columns(raw,q,marks,axis,projection):
    n=len(axis)
    if n<=1:
        return None
    # Each raw row's first/second vector represents its left/right word.
    vec=np.vstack([raw[:1,:768],raw[:,768:1536]]).astype(np.float32) @ projection
    syntax=np.column_stack((raw[:,1536:],q, *(marks==j for j in range(-1,7)))).astype(np.float32)
    edges=np.concatenate((np.zeros((1,syntax.shape[1]),np.float32),syntax,np.zeros((1,syntax.shape[1]),np.float32)))
    return vec,edges


def describe(word,edge,start,end):
    n=len(word)
    left=word[start]
    right=word[end-1]
    prefix=np.vstack((np.zeros((1,WIDTH),np.float32),np.cumsum(word,axis=0)))
    width=end-start
    inside=(prefix[end]-prefix[start])/width[:,None]
    prior=word[np.maximum(start-1,0)]*(start>0)[:,None]
    after=word[np.minimum(end,n-1)]*(end<n)[:,None]
    sizes=np.minimum(width,10)
    lengths=np.column_stack([(sizes==k)*4. for k in range(1,11)])
    # Squared differences and products measure whether two end words
    # and their immediate outside neighbours are compatible in context.
    return np.column_stack((prior,left,right,after,inside,left*right,abs(left-right),
                            prior*left,right*after,inside*left,inside*right,
                            edge[start],edge[end],lengths,start==0,end==n,
                            np.log1p(width),np.ones(len(width)))).astype(np.float32)


def candidates(n):
    end,start=np.nonzero((np.arange(n+1)[:,None]>np.arange(n)[None,:])
                         & (np.arange(n+1)[:,None]-np.arange(n)[None,:]<=KMAX))
    return start,end


def train_mask(y,start,end,n):
    # A positive requires both true edges and all known joins inside.
    # A single contradicted edge or a verified internal cut certifies a negative.
    boundary=np.r_[1,y,1]
    cuts=np.r_[0,np.cumsum(boundary==1)]
    unknown=np.r_[0,np.cumsum(boundary<0)]
    middle=cuts[end]-cuts[start+1]
    unrated=unknown[end]-unknown[start+1]
    positive=(boundary[start]==1)&(boundary[end]==1)&(middle==0)&(unrated==0)
    negative=(boundary[start]==0)|(boundary[end]==0)|(middle>0)
    return positive,negative


class Experiment:
    def __init__(self):
        self.h=surfaces(auxiliary=True)
        self.by=work_index(self.h)
        self.ptr=np.r_[0,np.cumsum([len(s["words"])-1 for s in self.h])]
        self.y=targets(self.h)
        self.annotation=rows(HISTORY/"answers.jsonl")
        self.proj=np.random.RandomState(4415).normal(size=(768,WIDTH)).astype(np.float32)/np.sqrt(768)
        self.marks=np.load(DATA/"migne_codes.npy")
        with np.load(DATA.parent/"phase_12_prosody/matched_logits.npz") as f:
            self.m6={k:f[k] for k in f if k!="starts"}

    def words(self,work):
        raw=raw_matrix(work)
        quantity=np.load(DATA/"quantity"/(work+".npy"),mmap_mode="r")
        off=0
        for i in self.by[work]:
            s=self.h[i]
            n=len(s["words"])
            sl=slice(off,off+n-1)
            marks=self.marks[self.ptr[i]:self.ptr[i+1]]
            yield i,columns(raw[sl],quantity[sl],marks,s["words"],self.proj)
            off+=n-1
        assert off==len(raw)

    def stats(self):
        CACHE.mkdir(parents=True,exist_ok=True)
        for work,idx in self.by.items():
            p=CACHE/(work+".npz")
            if p.exists():
                continue
            a,b,count,pos=None,None,0,0
            block_x,block_y=[],[]
            rng=np.random.RandomState(12012)
            for i,rep in self.words(work):
                y=self.y[self.ptr[i]:self.ptr[i+1]]
                if rep is None or not np.any(y>=0):
                    continue
                n=len(y)+1
                start,end=candidates(n)
                yes,no=train_mask(y,start,end,n)
                # Retain every certain true span and a seeded sample of
                # hard near-misses (one endpoint/width error) or random negatives.
                easy=np.r_[1,y,1]
                hard=no&((easy[start]==1)|(easy[end]==1))&((end-start)<=9)
                keep=yes|(no&(rng.rand(len(no))<np.where(hard,.65,.10)))
                if not keep.any():
                    continue
                x=describe(*rep,start[keep],end[keep])
                block_x.append(x)
                block_y.append(yes[keep])
                if sum(map(len,block_y))>=4300 or i==idx[-1]:
                    a,b=self.accumulate(block_x,block_y,a,b)
                    count+=sum(map(len,block_y));pos+=sum(np.sum(v) for v in block_y)
                    block_x,block_y=[],[]
            if block_y:
                a,b=self.accumulate(block_x,block_y,a,b)
                count+=sum(map(len,block_y));pos+=sum(np.sum(v) for v in block_y)
            assert count>0
            with p.with_suffix(".tmp").open("wb") as f:
                np.savez(f,gram=a,xy=b,n=count,positive=pos)
            p.with_suffix(".tmp").replace(p)
        print("sufficient statistics ready",flush=True)

    @staticmethod
    def accumulate(x,y,a,b):
        X=np.concatenate(x)
        Y=np.where(np.concatenate(y),1.,-1.).astype(np.float32)
        # Balanced resampling is constant across works; calibrate real
        # prevalence on representative within-training out-of-fold spans.
        weighted=X*np.where(Y>0,1.6,1.).astype(np.float32)[:,None]
        gram=weighted.T@X
        xy=weighted.T@Y
        if a is None:
            return gram,xy
        a+=gram
        b+=xy
        return a,b

    def fit(self):
        from scipy.linalg import cho_factor,cho_solve
        stats={}
        for work,ix in self.by.items():
            fold=self.h[ix[0]]["fold"]
            with np.load(CACHE/(work+".npz")) as f:
                if fold not in stats:
                    stats[fold]=(f["gram"].astype(float),f["xy"].astype(float))
                else:
                    stats[fold][0][:]+=f["gram"]
                    stats[fold][1][:]+=f["xy"]
        out={}
        OUT.mkdir(parents=True,exist_ok=True)
        for n in (2,3,4):
            for groups in combinations(range(4),n):
                key=training_key(groups)
                a=.55*stats[-1][0]
                b=.55*stats[-1][1]
                for g in groups:
                    a+=stats[g][0]; b+=stats[g][1]
                a.flat[::len(a)+1]+=RIDGE
                out[key]=cho_solve(cho_factor(a,lower=True,check_finite=False),b,check_finite=False).astype(np.float32)
                np.save(OUT/(key+".npy"),out[key])
        self.weights=out

    def sheet(self, groups, fold, all_sentences=False):
        key=training_key(groups)
        p=CACHE/f"predict_{key}_{fold}.npz"
        if p.exists():
            with np.load(p) as f:
                raw=f["raw"]
                ptr=f["ptr"]
                ix=f["sentence"]
            return ix,ptr,raw
        raw=[];ix=[];ptr=[0]
        for w,indices in self.by.items():
            if self.h[indices[0]]["fold"]!=fold:
                continue
            for i,rep in self.words(w):
                n=len(self.h[i]["words"])
                ix.append(i)
                start,end=candidates(n)
                ptr.append(ptr[-1]+len(start))
                if rep is None:
                    raw.append(np.zeros(1,np.float32))
                else:
                    raw.append(describe(*rep,start,end)@self.weights[key])
        ix=np.array(ix);ptr=np.array(ptr);raw=np.concatenate(raw)
        np.savez_compressed(p,sentence=ix,ptr=ptr,raw=raw)
        return ix,ptr,raw

    def eval(self):
        from combine import Blend
        groups_all=set(range(4))
        blend=Blend(list(FAMILIES))
        inner={}
        for fold in range(4):
            groups=groups_all-{fold}
            cal=blend.calibration(groups)
            # The inner words all belong to the training pool. A calibrator
            # on the same inner pool is model selection; the outer works never enter.
            dev=[]
            x,y=[],[]
            for v in sorted(groups):
                tr=groups-{v}
                si,p,r=self.sheet(tr,v)
                ix,gp,feat,_=blend.design(tr,v)
                assert np.array_equal(si,ix)
                base=feat@np.array(cal["coefficients"])+cal["intercept"]
                for j,i in enumerate(si):
                    a=self.annotation[i]
                    if a["reuse"] or a["gold"] is None:
                        continue
                    n=len(self.h[i]["words"])
                    rs=r[p[j]:p[j+1]]
                    start,end=candidates(n)
                    yes,_=train_mask(np.array(a["y"],dtype=np.int8),start,end,n)
                    x.append(rs);y.append(yes)
                    dev.append((int(i),base[gp[j]:gp[j+1]],rs))
            from sklearn.linear_model import LogisticRegression
            lr=LogisticRegression(C=1,max_iter=100).fit(np.concatenate(x)[:,None],np.concatenate(y))
            scale=float(lr.coef_[0,0]);bias=float(lr.intercept_[0])
            counts=defaultdict(lambda:np.zeros((len(CHOICES),3)))
            for i,z,rs in dev:
                for j,cuts in enumerate(decode(self.h[i],z,rs,scale,bias,CHOICES)):
                    bounds=[0,*cuts,len(self.h[i]["words"])]
                    got={(a+1,b) for a,b in zip(bounds,bounds[1:])}
                    ref=set(map(tuple,self.annotation[i]["gold"]))
                    counts[self.h[i]["work"]][j]+=(len(got&ref),len(got),len(ref))
            mean=np.mean([2*c[:,0]/(c[:,1]+c[:,2]) for c in counts.values()],axis=0)
            choice=CHOICES[int(np.argmax(mean))]
            d=OUT/f"fold{fold}"
            save(d/"choice.json",dict(groups=sorted(groups),families=FAMILIES,choice=choice,
                 span_calibration=[scale,bias],gap_calibration=cal,validation_macro=mean.tolist()))
            si,p,r=self.sheet(groups,fold)
            _,gp,features,_=blend.design(groups,fold)
            z=features@np.array(cal["coefficients"])+cal["intercept"]
            cut=np.zeros(len(z),bool)
            for j,i in enumerate(si):
                (ends,)=decode(self.h[i],z[gp[j]:gp[j+1]],r[p[j]:p[j+1]],scale,bias,[choice])
                cut[gp[j]+np.asarray(ends,dtype=int)-1]=True
            np.savez_compressed(d/"predictions.npz",sentence=si,indptr=gp,cut=cut)
            print("outer",fold,choice,flush=True)
        r=recount([OUT/f"fold{f}/predictions.npz" for f in range(4)],OUT.name)
        print(r["clean"],flush=True)


def decode(s,z,rs,scale,bias,choices):
    n=len(s["words"])
    if n==1:
        return [[] for _ in choices]
    unit=Sentence(s["text"],s["words"])
    start,end=unit.start,unit.end
    margins=np.r_[0,z,0]
    pref=np.r_[0,np.cumsum(np.logaddexp(0.,margins))]
    logp=-np.logaddexp(0.,-margins)
    logp[[0,-1]]=0
    independent=np.exp(logp[start]+logp[end]-pref[end]+pref[start+1])
    short=end-start<=KMAX
    fitted=independent.copy()
    # Both layouts are ordered first by exclusive end, next by start.
    fitted[short]=expit(scale*rs+bias)
    return unit.decode(unit.reward(independent,fitted,choices))


if __name__=="__main__":
    e=Experiment()
    e.stats()
    e.fit()
    e.eval()
