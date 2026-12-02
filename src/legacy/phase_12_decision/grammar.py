"""Learn a context-sensitive boundary classifier from public raw forms and dependency templates."""
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import os
import sys
import zlib
from common import DATA, HERE, MODEL, ROOT, control_threads, read, rows, save, sha, surfaces, work_index
control_threads()
import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit
from ridge import targets
sys.path.insert(1,str(HERE.parent/"phase_12_prosody"))
from syntax import Model, parse, EXT, MODELNAME

OUT=MODEL/"grammar"
CACHE=DATA/"grammar"
SOURCE=DATA.parent/"phase_12_prosody/udpipe_proiel"
D=1<<18


@lru_cache(300000)
def key(s):
    h=zlib.crc32(s.encode("utf8"))
    return h&(D-1), 1. if h&(1<<31) else -1.


def attributes(node,token):
    head,pos,rel,morph,lemma=node
    feat=dict(p.split("=",1) for p in morph.split("|") if "=" in p)
    return (token.casefold(),lemma.casefold(),pos,rel,feat.get("Case","_"),feat.get("Number","_"),
            feat.get("Gender","_"),feat.get("VerbForm","_"),feat.get("Mood","_"),feat.get("Voice","_"),
            feat.get("PronType","_"))


def bucket(k):
    return str(max(-5,min(5,k)))


def extract(sentence,nodes,marks,quantity):
    axis=sentence["words"];text=sentence["text"]
    n=len(nodes)
    assert len(axis)==n
    words=[text[a:b] for a,b in axis]
    tags=[attributes(node,token) for node,token in zip(nodes,words)]
    margin=("<EDGE>",)*11
    def tag(j):
        return tags[j] if 0<=j<n else margin
    heads=np.array([v[0] for v in nodes])
    ancestor=[]
    for k in range(n):
        path=[k];j=int(heads[k])
        while j>=0 and j not in path:
            path.append(j);j=int(heads[j])
        ancestor.append(path)
    results=[]
    for i,(v,u) in enumerate(zip(axis,axis[1:])):
        j=i+1
        window=[tag(k) for k in range(i-2,i+4)]
        left,right=tags[i],tags[j]
        fs=[]
        for offset,t in enumerate(window):
            # Relative position gives different weight to e.g. an infinitive
            # on the left and the same infinitive on the right.
            for col,val in enumerate(t):
                if val!="_":
                    fs.append(f"{offset}:{col}:{val}")
            fs.extend([f"wordend:{offset}:{t[0][-3:]}",f"wordstart:{offset}:{t[0][:3]}"])
        for a,b in ((0,1),(1,2),(2,3),(3,4),(4,5),(1,3),(2,4)):
            for col in (0,1,2,3,4,7):
                fs.append(f"bg:{a}{b}:{col}:"+window[a][col]+"|"+window[b][col])
        for col in (2,3,4):
            for a in (0,1,2):
                fs.append(f"tri:{a}:{col}:"+"|".join(t[col] for t in window[a:a+3]))
        for c,d in ((2,3),(3,2),(0,2),(2,0),(0,3),(3,0),(2,4),(4,2),(7,3),(3,7)):
            fs.append(f"lr:{c}{d}:{left[c]}|{right[d]}")
        common=next((h for h in ancestor[i] if h in ancestor[j]),-1)
        if common>=0:
            l=ancestor[i].index(common);r=ancestor[j].index(common)
            path=[nodes[k][2]+"^" for k in ancestor[i][:l]]+[nodes[k][2]+"v" for k in ancestor[j][:r][::-1]]
            signature="|".join(path) if len(path)<=6 else "long"
            fs.extend(["path:"+signature,"pathpos:"+left[2]+signature+right[2],
                       "lca:"+tags[common][2]+bucket(l)+bucket(r)])
        cross=np.flatnonzero((heads>=0)&((np.arange(n)<=i)!=(heads<=i)))
        fs.append("cross_n:"+bucket(len(cross)))
        for k in cross:
            rel=nodes[k][2];ori="R" if k<=i else "L"
            fs.extend(["cross:"+ori+rel,"crossAt:"+ori+rel+bucket(int(k-i)),
                       "crossPos:"+ori+rel+tags[k][2]+tags[int(heads[k])][2]])
        for v in (i,j):
            h=int(heads[v])
            fs.extend([f"head:{v-i}:{nodes[v][2]}:{bucket(h-v)}",f"hpos:{v-i}:{tag(h)[2]}{tags[v][2]}"])
        p=text[axis[i][1]:axis[j][0]].strip() or "_"
        fs.extend(["edition:"+str(marks[i]),"dual:"+str(marks[i])+"|"+p,"hartel:"+p,
                   "edges:"+bucket(i+1)+"|"+bucket(n-j)])
        for k in (0,1,2,3):
            fs.append("MP"+str(marks[i])+p+str(k)+left[k]+right[k])
        counter=defaultdict(float)
        for f in fs:
            h,sign=key(f)
            counter[h]+=sign
        for k,val in enumerate(quantity[i]):
            if val:
                counter[D+k]=float(np.clip(val,-4,4))
        counter[D+quantity.shape[1]]=1.
        results.append(counter)
    return results


def prepare(public):
    CACHE.mkdir(parents=True,exist_ok=True)
    globalptr=np.r_[0,np.cumsum([len(s["words"])-1 for s in public])]
    ed=np.load(DATA/"migne_codes.npy")
    parser=None
    for work,ii in work_index(public).items():
        path=CACHE/(work+".npz")
        if path.exists():
            continue
        p=SOURCE/(work+".jsonl")
        if p.exists():
            trees=rows(p)
        else:
            if parser is None:
                parser=Model.load(str(EXT/MODELNAME))
            trees=[dict(sid=public[i]["sid"],nodes=parse(parser,public[i]["text"],public[i]["words"])) for i in ii]
        quantity=np.load(DATA/"quantity"/(work+".npy"),mmap_mode="r")
        first=globalptr[ii[0]]
        data=[];indices=[];ptr=[0]
        for i,tree in zip(ii,trees):
            s=public[i]
            assert s["sid"]==tree["sid"]
            lo,hi=globalptr[i:i+2]
            ar=extract(s,tree["nodes"],ed[lo:hi],quantity[lo-first:hi-first])
            for counter in ar:
                indices.extend(counter);data.extend(counter.values());ptr.append(len(data))
        mat=sparse.csr_matrix((np.asarray(data,np.float32),np.asarray(indices,np.int32),np.asarray(ptr,np.int32)),
                              shape=(len(ptr)-1,D+quantity.shape[1]+1))
        assert mat.shape[0]==globalptr[ii[-1]+1]-first
        sparse.save_npz(path,mat)
    return globalptr


def main():
    from sklearn.linear_model import SGDClassifier
    h=surfaces(auxiliary=True)
    works=work_index(h)
    ptr=prepare(h)
    y=np.load(DATA/"augmented_training/labels.npy") if OUT.name=="grammar_aug" else targets(h)
    x=sparse.vstack([sparse.load_npz(CACHE/(w+".npz")) for w in works],format="csr")
    f=np.repeat([s["fold"] for s in h],np.diff(ptr))
    OUT.mkdir(parents=True,exist_ok=True)
    for n in (1,2,3,4):
        for groups in combinations(range(4),n):
            d=OUT/("train_"+"".join(map(str,groups)))
            d.mkdir(parents=True,exist_ok=True)
            valid=(np.isin(f,groups)|(f==-1))&(y>=0)
            train=x[valid];labels=y[valid];sw=np.where(f[valid]<0,.55,1).astype(np.float32)
            # Two regularization strengths give calibration an alternative
            # when auxiliary morphology or literal lexical patterns are noisy.
            coef=[]
            for reg in (1.5e-4,5e-4):
                clf=SGDClassifier(loss="log_loss",alpha=reg,max_iter=45,tol=None,shuffle=True,average=True,
                                  fit_intercept=False,random_state=1432,learning_rate="optimal")
                clf.fit(train,labels,sample_weight=sw)
                coef.append(clf.coef_[0])
            weights=np.column_stack(coef)
            np.save(d/"weights.npy",weights)
            save(d/"training.json",dict(groups=groups,rows=len(labels),n_aux=int(np.sum(f[valid]<0)),
                                        regularization=[1.5e-4,5e-4],epochs=45,seed=1432,code=sha(Path(__file__))))
            for v in sorted(set(range(4))-set(groups)):
                si=np.flatnonzero([s["fold"]==v for s in h])
                pp=np.r_[0,np.cumsum(np.diff(ptr)[si])]
                pred=x[f==v]@weights
                assert len(pred)==pp[-1]
                np.savez_compressed(d/f"predict_{v}.npz",sentence=si,indptr=pp,value=pred)
            print(groups,len(labels),flush=True)


if __name__=="__main__":
    if "--augmented" in sys.argv:
        OUT=MODEL/"grammar_aug"
    main()
