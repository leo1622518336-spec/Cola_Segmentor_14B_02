"""Learn complete interval patterns from Latin lemma, inflection, and dependency-role combinations."""
from functools import lru_cache
from itertools import combinations
import sys
import zlib
from common import DATA, HERE, HISTORY, MODEL, control_threads, read, rows, save, sha, surfaces, work_index
control_threads()
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import SGDClassifier
from train_spans import candidates,train_mask
from combine import training_key
sys.path.insert(1,str(HERE.parent/"phase_12_prosody"))
from syntax import parse

D=1<<18
OUT=MODEL/"frame_spans"
CACHE=DATA/"frame_spans"
TREES=DATA.parent/"phase_12_prosody/udpipe_proiel"


@lru_cache(150000)
def token_id(s):
    return zlib.crc32(s.encode("utf8"))


def design(s,tree):
    w=[s["text"][a:b].casefold().replace("v","u").replace("j","i") for a,b in s["words"]]
    start,end=candidates(len(w));width=end-start
    attrs=[]
    for node,word in zip(tree,w):
        h,pos,dep,morph,lemma=node
        feats=dict(v.split("=",1) for v in morph.split("|") if "=" in v)
        attrs.append([word,lemma.casefold(),pos,dep,feats.get("Case","_"),feats.get("Number","_"),
                      feats.get("VerbForm","_"),feats.get("Mood","_"),word[-3:],word[:3],feats.get("Gender","_")])
    tags=np.array([[token_id(v) for v in row] for row in [["<BOS>"]*11,*attrs,["<EOS>"]*11]],np.uint64)
    tags_by=[tags[start],tags[start+1],tags[end],tags[end+1]]
    A,L,R,B=tags_by
    keys=[]
    def put(*arrays):
        code=np.full(len(start),token_id("t"+str(len(keys))),np.uint64)
        for arr in arrays:
            code=(code^np.asarray(arr,np.uint64))*np.uint64(16777619)
        code^=code>>np.uint64(16)
        keys.append((code&np.uint64(D-1)).astype(np.int32))
    size=np.minimum(width,12)
    put(size);put(np.minimum(start,5),np.minimum(len(w)-end,5));put(start==0,end==len(w))
    for pos in tags_by:
        for c in (0,1,2,3,4,6,8):put(pos[:,c])
    for c in (0,1,2,3,4,5,6,7,8):
        put(L[:,c],R[:,c]);put(L[:,c],size);put(R[:,c],size)
    for x,y in ((A,L),(R,B),(A,B),(L,B),(A,R)):
        for c in (1,2,3):put(x[:,c],y[:,c])
    for a,b in ((1,2),(2,1),(1,3),(3,1),(2,3),(3,2),(4,2),(2,4),(8,3),(3,8),(5,6),(6,5)):
        put(L[:,a],R[:,b])
    for k in range(2):
        middle=tags[np.minimum(start+k+2,end)]
        before=tags[np.maximum(end-1-k,start+1)]
        for c in (1,2,3):
            put(L[:,c],middle[:,c]);put(before[:,c],R[:,c])
    for k,(c,label) in enumerate(((6,"Fin"),(6,"Part"),(6,"Inf"),(2,"CCONJ"),(2,"SCONJ"),(2,"ADP"),(3,"root"),(3,"conj"))):
        pref=np.r_[0,np.cumsum(tags[1:-1,c]==token_id(label))]
        count=np.minimum(pref[end]-pref[start],3)
        put(count,size);put(count,L[:,2],R[:,2])
    return np.column_stack(keys),start,end


def sparse(table):
    n,dim=table.shape
    return csr_matrix((np.ones(n*dim,np.float32),table.reshape(-1),np.arange(n+1,dtype=np.int64)*dim),shape=(n,D))


def materials(h,by):
    answers=rows(HISTORY/"answers.jsonl")
    folds=[];xx=[];yy=[]
    rng=np.random.RandomState(4271)
    for w,ii in by.items():
        folder=CACHE/(w+".npz")
        if not folder.exists():
            trees=rows(TREES/(w+".jsonl"))
            xx1=[];yy1=[]
            for i,tree in zip(ii,trees):
                a=answers[i]
                if a["reuse"] or all(y is None for y in a["y"]):continue
                assert h[i]["sid"]==tree["sid"]
                x,s,e=design(h[i],tree["nodes"])
                y=np.array([-1 if t is None else t for t in a["y"]])
                yes,no=train_mask(y,s,e,len(y)+1)
                edges=np.r_[1,y,1]
                hard=(edges[s]==1)|(edges[e]==1)
                keep=yes|(no&(rng.rand(len(yes))<np.where(hard,.28,.05)))
                xx1.append(x[keep]);yy1.append(yes[keep])
            np.savez_compressed(folder,design=np.vstack(xx1),label=np.concatenate(yy1))
        with np.load(folder) as file:
            design_matrix=file["design"];y=file["label"]
        xx.append(design_matrix);yy.append(y);folds.extend([h[ii[0]]["fold"]]*len(y))
    return sparse(np.vstack(xx)),np.concatenate(yy),np.array(folds)


def main():
    OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
    h=surfaces();by=work_index(h)
    X,Y,folds=materials(h,by);weights={}
    for n in (2,3,4):
        for g in combinations(range(4),n):
            k=training_key(g);p=OUT/(k+".npy")
            if p.exists():
                weights[k]=np.load(p);continue
            mask=np.isin(folds,g)
            clf=SGDClassifier(loss="log_loss",alpha=.0006,fit_intercept=True,average=True,max_iter=32,
                              tol=None,random_state=1312).fit(X[mask],Y[mask])
            coeff=np.r_[clf.coef_[0],clf.intercept_].astype(np.float32)
            np.save(p,coeff);weights[k]=coeff
            save(OUT/(k+".json"),dict(groups=g,examples=int(mask.sum()),positive=int(Y[mask].sum()),sha256=sha(p)))
    del X,Y,folds
    for f in range(4):
        keys=[k for k in weights if str(f) not in k]
        coef=np.stack([weights[k] for k in keys],axis=1)
        idx=[];ptr=[0];scores=[]
        for w,ii in by.items():
            if h[ii[0]]["fold"]!=f:continue
            for i,tree in zip(ii,rows(TREES/(w+".jsonl"))):
                x,s,e=design(h[i],tree["nodes"])
                z=sparse(x)@coef[:-1]+coef[-1]
                scores.append(z);idx.append(i);ptr.append(ptr[-1]+len(z))
        Z=np.vstack(scores)
        for c,k in enumerate(keys):
            np.savez_compressed(OUT/f"train_{k}_fold{f}.npz",sentence=idx,ptr=ptr,score=Z[:,c])
        print("predicted",f,len(idx),len(Z),flush=True)


def load_rows(key,fold):
    with np.load(OUT/f"train_{key}_fold{fold}.npz") as f:
        idx=f["sentence"];ptr=f["ptr"];z=f["score"]
    return {int(i):z[ptr[j]:ptr[j+1]] for j,i in enumerate(idx)}


@lru_cache(None)
def weights(key):
    return np.load(OUT/(key+".npy"))


def apply(s,parser,key):
    x,_,_=design(s,parse(parser,s["text"],s["words"]))
    w=weights(key)
    return sparse(x)@w[:-1]+w[-1]


def features(start,end,score):
    short=end-start<=18
    z=np.zeros(len(start),np.float32);z[short]=score
    return np.column_stack((z,z*(end-start<=5),z*((start==0)|(end==end.max()))))


if __name__=="__main__":
    main()
