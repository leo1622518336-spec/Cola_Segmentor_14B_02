"""Transfer a separately annotated rhetorical-parallelism task from Augustine's sermons."""
from bisect import bisect_left, bisect_right
from functools import lru_cache
import pickle
import sys
from zipfile import ZipFile

from common import DATA, HERE, MODEL, ROOT, control_threads, save, sha, surfaces
control_threads()
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
sys.path.insert(1,str(HERE.parent/"phase_12_prosody"))
sys.path.insert(1,str(HERE.parent/"phase_11_small_model_colometry"))
from spans import layout
from prose import sentence_axes
from edition import norm

ARCHIVE=ROOT/"assets/phase_12_decision/augustine.zip"
COMMIT="3a1e624a72a869f151004de4bce5baa321087fb6"
OUT=MODEL/"augustine_parallelism"
CACHE=DATA/"parallel_arms.npy"
CONNECTORS=set("et aut uel sed autem atque ut si ne quia quoniam cum nam nec neque enim at ubi quod quam sicut sic ita tamen quomodo neque an non iam qui quae quid quo hoc ille his in per ad a ab ex pro sine de".split())


def punc(gap):
    return max((4 if c in ".!?" else 3 if c in ";:" else 2 if c=="," else 0 for c in gap),default=0)


def gram_set(words):
    return {tuple(words[k:k+8]) for k in range(len(words)-7)}


def matrices(text,axis):
    n=len(axis)
    words=np.array([norm(text[a:b]) for a,b in axis])
    start,end,_=layout(n)
    length=end-start
    cols=[np.array([int(w in CONNECTORS) for w in words]),
          np.array([len(w) for w in words]),np.array([sum(c in "aeiouy" for c in w) for w in words])]
    marks=np.array([4,*[punc(text[b:c]) for (_,b),(c,_) in zip(axis,axis[1:])],4])
    pfx=np.r_[0,np.cumsum(marks>=2)]
    edges=[np.log1p(length),np.log1p(start),np.log1p(n-end),start==0,end==n,
           marks[start],marks[end],pfx[end]-pfx[start+1]]
    for c in cols:
        edges.extend((c[start],c[end-1],(np.r_[0,np.cumsum(c)][end]-np.r_[0,np.cumsum(c)][start])/length))
    strings=[words,np.array([w[:3] for w in words]),np.array([w[-2:] for w in words]),cols[0]]
    left=np.zeros((len(start),4),np.float32);right=left.copy()
    local_start=np.zeros((n,3),np.float32);local_end=local_start.copy()
    for d in range(1,min(30,n-1)+1):
        eq=np.column_stack([x[:-d]==x[d:] for x in strings])
        for k in range(3):
            local_start[:-d,k]=np.maximum(local_start[:-d,k],eq[:,k]/np.sqrt(d))
            local_end[d:,k]=np.maximum(local_end[d:,k],eq[:,k]/np.sqrt(d))
        cnt=np.vstack([np.zeros((1,4)),np.cumsum(eq,axis=0)])
        eligible=(length<=d)&(d-length<=6)
        for side,ok,shift in ((right,eligible&(end+d<=n),0),(left,eligible&(start>=d),-d)):
            if ok.any():
                u=start[ok]+shift;v=end[ok]+shift
                agree=cnt[v]-cnt[u]
                # Smooth singleton matches, and mildly discount a distant partner.
                rate=(agree+.75*(eq[u].astype(float)+eq[v-1]))/(1.5+length[ok,None])
                rate/=1.+.04*(d-length[ok,None])
                side[ok]=np.maximum(side[ok],rate)
    X=np.column_stack((*edges,left,right,local_start[start],local_end[start],local_start[end-1],local_end[end-1]))
    best=np.column_stack((np.maximum(left,right)[:,:3],np.maximum(local_start[start,0],local_end[start,0])))
    return start,end,X.astype(np.float32),best


def train():
    OUT.mkdir(parents=True,exist_ok=True)
    trained=OUT/"boost.pkl"
    if trained.exists():
        return pickle.loads(trained.read_bytes())
    reserved=set()
    for s in surfaces(auxiliary=True):
        reserved.update(gram_set([norm(s["text"][a:b]) for a,b in s["words"]]))
    rng=np.random.RandomState(19937)
    xx=[];yy=[];n_docs=0;found=0;excluded=0;seen=0
    with ZipFile(ARCHIVE) as corpus:
        assert corpus.comment.decode()==COMMIT
        for name in sorted(n for n in corpus.namelist() if "/data/original/" in n and n.endswith(".ann")):
            txt=corpus.read(name[:-4]+".txt").decode("utf-8-sig")
            annotated=[]
            for line in corpus.read(name).decode("utf-8-sig").splitlines():
                if not line.startswith("T") or "\tParallelArm " not in line:
                    continue
                descriptor=line.split("\t")[1]
                if ";" in descriptor:
                    continue
                _,a,b=descriptor.split()
                annotated.append((int(a),int(b)))
            n_docs+=1
            for a,b,axis in sentence_axes(txt):
                if len(axis)<2:
                    continue
                seen+=1
                text=txt[a:b]
                if reserved & gram_set([norm(text[p:q]) for p,q in axis]):
                    excluded+=1
                    continue
                first=[a+p for p,_ in axis];last=[a+q for _,q in axis]
                gold=set()
                for u,v in annotated:
                    if u<a or v>b:
                        continue
                    left=bisect_right(last,u);right=bisect_left(first,v)
                    if left<right and first[left]>=u and last[right-1]<=v:
                        gold.add((left,right))
                start,end,F,_=matrices(text,axis)
                label=np.array([(i,j) in gold for i,j in zip(start,end)])
                found+=int(label.sum())
                keep=label|((end-start<=26)&(rng.rand(len(start))<.075))
                if keep.any():
                    xx.append(F[keep]);yy.append(label[keep])
            if n_docs%20==0:
                print("sermons",n_docs,found,flush=True)
    X=np.vstack(xx);Y=np.concatenate(yy)
    assert n_docs==80 and found>2500
    model=HistGradientBoostingClassifier(max_iter=110,max_leaf_nodes=20,l2_regularization=3.,
           learning_rate=.07,min_samples_leaf=40,early_stopping=False,random_state=123).fit(X,Y)
    trained.write_bytes(pickle.dumps(model,protocol=5))
    save(OUT/"source.json",dict(source="https://github.com/Mythologos/Augustinian-Sermon-Parallelisms",commit=COMMIT,
         archive_sha256=sha(ARCHIVE),model_sha256=sha(trained),sermons=n_docs,usable_positive_arms=found,
         sampled_intervals=len(Y),sentences=seen,overlap_excluded=excluded,task="Detect an annotated parallel arm",
         cyclic_source_overlap="Exclude every training sentence sharing an eight-word sequence with any target or auxiliary work"))
    return model


@lru_cache(None)
def external_model():
    return pickle.loads((OUT/"boost.pkl").read_bytes())


def infer(text,axis,model=None):
    model=model or external_model()
    start,end,X,summary=matrices(text,axis)
    z=model.decision_function(X).astype(np.float32)
    return np.column_stack((z,z*(end-start<=8),summary)).astype(np.float32)


def prepare():
    model=train()
    if CACHE.exists():
        return
    h=surfaces()
    total=sum(len(s["words"])*(len(s["words"])+1)//2 for s in h)
    temp=CACHE.with_suffix(".partial.npy")
    table=np.lib.format.open_memmap(temp,mode="w+",dtype=np.float32,shape=(total,6))
    cursor=0
    for i,s in enumerate(h):
        x=infer(s["text"],s["words"],model)
        table[cursor:cursor+len(x)]=x;cursor+=len(x)
        if (i+1)%1000==0:
            print("sentences",i+1,flush=True)
    assert cursor==len(table)
    table.flush();del table
    temp.replace(CACHE)


if __name__=="__main__":
    prepare()
