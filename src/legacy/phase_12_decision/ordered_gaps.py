"""Cross-fit categorical word and dependency evidence for an internal colon boundary."""
import argparse
from functools import lru_cache
from hashlib import blake2b
from itertools import combinations
from pathlib import Path
import re
import sys
from time import monotonic

from common import DATA, HISTORY, MODEL, ROOT, control_threads, read, rows, save, sha, surfaces, work_index
control_threads()
import numpy as np

from combine import Blend, training_key
from external_intervals import bezae_archive, fell_rows
from punctuation_adapter import archived as restored_archive
from ridge import phil_matrix, raw_matrix

FAMILIES = ("latin_migne", "quantity_migne", "phil_migne", "lamb_migne", "grammar")
CACHE = DATA / "ordered_gaps"
OUT = MODEL / "ordered_gaps"
RUNTIME = ROOT / "assets/phase_12_decision/catboost_runtime"
SETTINGS = dict(iterations=280, depth=6, learning_rate=.075, l2_leaf_reg=8.,
                border_count=32, one_hot_max_size=12, max_ctr_complexity=1,
                random_seed=71291, allow_writing_files=False, verbose=False,
                loss_function="Logloss", thread_count=2)
PUNCT = re.compile(r"[,;:.!?]")
PUNCT_ORDER = " ,;:.!?"
MIX = .34


@lru_cache(None)
def library():
    sys.path.insert(1,str(RUNTIME))
    from catboost import CatBoostClassifier, FeaturesData, Pool, __version__
    if __version__ != "1.2.10":
        raise RuntimeError("This fit uses CatBoost 1.2.10")
    return CatBoostClassifier, FeaturesData, Pool


@lru_cache(maxsize=150000)
def category(value):
    return int.from_bytes(blake2b(value.encode("utf-8"),digest_size=8).digest(),"little")


@lru_cache(None)
def projection(width,seed):
    rng = np.random.RandomState(seed)
    return rng.normal(size=(width,10)).astype(np.float32) / np.sqrt(width)


def contextual(x,width,seed):
    left=np.asarray(x[:,:width],np.float32)
    right=np.asarray(x[:,width:width*2],np.float32)
    norms=np.linalg.norm(left,axis=1)*np.linalg.norm(right,axis=1)
    cos=(left*right).sum(1)/np.maximum(norms,1e-6)
    proj=projection(width,seed)
    return np.column_stack((left@proj,right@proj,cos,np.sqrt(((left-right)**2).mean(1))))


def distances(index,flag):
    prev=np.maximum.accumulate(np.where(flag,index,-20))
    following=np.minimum.accumulate(np.where(flag,index,len(index)+20)[::-1])[::-1]
    return np.minimum(20,index-prev),np.minimum(20,following-index)


def sentence_features(sentence,nodes,raw,phil,modern,quantity,migne,fell,lines,restored):
    """The caller supplies read-only signals reconstructed by the same raw inference pipeline."""
    from lexical import form
    axis=sentence["words"];txt=sentence["text"]
    n=len(axis);g=n-1
    assert g>0 and all(len(z)==g for z in (raw,phil,modern,quantity,migne,fell,lines,restored))
    words=[form(txt[a:b]) for a,b in axis]
    lemmas=[form(node[4]) for node in nodes]
    pos=[node[1] for node in nodes];rel=[node[2] for node in nodes]
    morph=[dict(p.split("=",1) for p in node[3].split("|") if "=" in p) for node in nodes]
    head=np.array([node[0] for node in nodes])
    assert len(nodes)==n and np.all((head>=-1)&(head<n))
    role=[m.get("Case","_")+"/"+m.get("VerbForm","_")+"/"+m.get("Mood","_") for m in morph]
    finite=np.array(["Mood" in m or m.get("VerbForm")=="Fin" for m in morph])
    hartel=np.array([max((PUNCT_ORDER.index(c) for c in PUNCT.findall(txt[b:a])),default=0)
                     for (_,b),(a,_) in zip(axis,axis[1:])])
    index=np.arange(g);wi=np.arange(n)
    crossing=np.zeros(n+1,np.int32)
    tied=head>=0
    np.add.at(crossing,np.minimum(head[tied],wi[tied]),1)
    np.add.at(crossing,np.maximum(head[tied],wi[tied]),-1)
    crossing=np.cumsum(crossing)[:g]
    prev_finite,next_finite=distances(wi,finite)
    cats=[]
    for j in range(g):
        k=j+1
        near_left=lemmas[j-1] if j else "<"
        near_right=lemmas[k+1] if k+1<n else ">"
        l=lemmas[j];r=lemmas[k];lp=pos[j];rp=pos[k];ld=rel[j];rd=rel[k]
        forms=(words[j],words[k],l,r,near_left,near_right,
               words[j][-3:],words[k][:3],words[k][-3:],lp,rp,ld,rd,
               role[j],role[k],lp+"/"+rp,ld+"/"+rd,role[j]+"/"+role[k],
               l+"/"+r,l+"/"+rp,lp+"/"+r,near_left+"/"+l,r+"/"+near_right,
               lemmas[head[j]] if head[j]>=0 else "<",lemmas[head[k]] if head[k]>=0 else "<",
               (rel[j-1] if j else "<")+"/"+ld+"/"+rd,
               ld+"/"+rd+"/"+(rel[k+1] if k+1<n else ">"))
        cats.append([category(v) for v in forms])
    hints=[hartel,migne,fell[:,0],fell[:,1],
           (hartel>0).astype(int)+(migne>0)+(fell[:,0]>0),index+1,g-index,
           (index+1)/n,crossing,np.clip(head[:-1]-index,-12,12),np.clip(head[1:]-(index+1),-12,12),
           head[:-1]==index+1,head[1:]==index,prev_finite[:-1],next_finite[1:]]
    for mark in (hartel,migne,fell[:,0]):
        hints.extend(distances(index,mark>0))
    for lp in (lines,restored):
        hints.extend((lp[:,1]-lp[:,0],lp[:,2]-lp[:,0]))
    attention=np.asarray(phil[:,1024:],np.float32).reshape(g,24,8)
    numeric=np.column_stack((*hints,raw[:,1536:],quantity,contextual(raw,768,431),
                             contextual(phil,512,432),contextual(modern,768,433),
                             attention.mean(2),attention.max(2))).astype(np.float32)
    assert np.isfinite(numeric).all()
    return numeric,np.array(cats,np.uint64)


def archived_features():
    lock=CACHE/"manifest.json"
    if not lock.exists() or read(lock).get("format_version")!=1:
        CACHE.mkdir(parents=True,exist_ok=True)
        public=surfaces();ptr=np.r_[0,np.cumsum([len(s["words"])-1 for s in public])]
        fell=fell_rows(None);lines=bezae_archive();restored=restored_archive(len(public))
        marks=np.load(DATA/"migne_codes.npy",mmap_mode="r")
        num=cat=None
        for wi,(work,ids) in enumerate(work_index(public).items()):
            assert ids==list(range(ids[0],ids[-1]+1))
            raw=raw_matrix(work);modern=np.load(DATA/"lamb"/(work+".npy"),mmap_mode="r")
            quantity=np.load(DATA/"quantity"/(work+".npy"),mmap_mode="r")
            parsed=rows(DATA.parent/"phase_12_prosody/udpipe_proiel"/(work+".jsonl"))
            with np.load(DATA/"philberta"/(work+".npz")) as f:
                assert f["sid"].tolist()==[public[i]["sid"] for i in ids]
                phil=phil_matrix(f["vector"],f["attention"].astype(np.float32),f["word_ptr"])
            for k,i in enumerate(ids):
                a,b=ptr[i:i+2];start=ptr[ids[0]];sl=slice(a-start,b-start)
                assert parsed[k]["sid"]==public[i]["sid"]
                if a==b:
                    continue
                x,c=sentence_features(public[i],parsed[k]["nodes"],raw[sl],phil[sl],modern[sl],quantity[sl],
                                      marks[a:b],fell[i],lines[i],restored[i])
                if num is None:
                    num=np.lib.format.open_memmap(CACHE/"numeric.npy","w+",np.float32,(int(ptr[-1]),x.shape[1]))
                    cat=np.lib.format.open_memmap(CACHE/"categorical.npy","w+",np.uint64,(int(ptr[-1]),c.shape[1]))
                num[a:b]=x;cat[a:b]=c
            if wi%15==0:
                print("text features",wi+1,work,flush=True)
        num.flush();cat.flush()
        save(lock,dict(format_version=1,axis=sha(HISTORY/"hartel.jsonl"),gaps=int(ptr[-1]),numeric=num.shape[1],
                       categorical=cat.shape[1],numeric_sha256=sha(CACHE/"numeric.npy"),
                       categorical_sha256=sha(CACHE/"categorical.npy")))
    files=read(lock)
    assert files["axis"]==sha(HISTORY/"hartel.jsonl")
    return [np.load(CACHE/(name+".npy"),mmap_mode="r") for name in ("numeric","categorical")]


def pool(numeric,categoricals,y=None):
    _,Features,Pool=library()
    # CatBoost requires an object array of UTF-8 byte strings. Reuse strings
    # within this pool; their values depend only on the supplied raw tokens.
    unique,inverse=np.unique(categoricals.ravel(),return_inverse=True)
    labels=np.asarray([str(int(i)).encode("ascii") for i in unique],dtype=object)
    c=labels[inverse].reshape(categoricals.shape)
    return Pool(Features(num_feature_data=np.ascontiguousarray(numeric,np.float32),cat_feature_data=c),
                label=y,thread_count=2)


def boundary_inputs(base,ptr):
    # Other nearby boundary hypotheses help distinguish a weak division from
    # a competing stronger neighbour. Padding never reaches the next sentence.
    neighbor=np.zeros((len(base),8),np.float32)
    for a,b in zip(ptr,ptr[1:]):
        if b-a>1:
            neighbor[a+1:b,:4]=base[a:b-1,[0,2,6,8]]
            neighbor[a:b-1,4:]=base[a+1:b,[0,2,6,8]]
    return np.column_stack((base,neighbor))


def two_logits(learner,p):
    return np.column_stack([learner.predict(p,prediction_type="RawFormulaVal",ntree_end=trees,thread_count=2)
                            for trees in (SETTINGS["iterations"]//2,SETTINGS["iterations"])]).astype(np.float32)


@lru_cache(None)
def deployment(key):
    folder=OUT/("train_"+key);m=read(folder/"fit.json")
    assert m["settings"]==SETTINGS and m["folds"]==list(map(int,key)) and sha(folder/"model.cbm")==m["sha256"]
    model=library()[0]()
    model.load_model(str(folder/"model.cbm"))
    return model


def predict_new(key,base,numeric,categorical):
    inp=boundary_inputs(base,[0,len(base)])
    return two_logits(deployment(key),pool(np.column_stack((inp,numeric)),categorical))


def stored(key,fold,ids,ptr):
    assert str(fold) not in key
    with np.load(OUT/("train_"+key)/f"predict_{fold}.npz") as f:
        assert np.array_equal(ids,f["sentence"]) and np.array_equal(ptr,f["indptr"])
        return f["logits"]


def fit(blend,key,num,cat):
    tic=monotonic();groups=set(map(int,key));folder=OUT/("train_"+key)
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/"model.cbm"
    if not (folder/"fit.json").exists():
        inputs=[];positions=[];ys=[]
        for v in sorted(groups):
            _,ptr,base,pos=blend.design(groups-{v},v)
            y=blend.y[pos];valid=y>=0
            inputs.append(boundary_inputs(base,ptr)[valid]);positions.append(pos[valid]);ys.append(y[valid])
        pos=np.concatenate(positions);y=np.concatenate(ys)
        p=pool(np.column_stack((np.vstack(inputs),num[pos])),cat[pos],y)
        learner=library()[0](**SETTINGS).fit(p)
        tmp=path.with_suffix(".tmp")
        learner.save_model(str(tmp),format="cbm");tmp.replace(path)
        save(folder/"fit.json",dict(folds=sorted(groups),gaps=len(y),positives=int(y.sum()),
             base_families=FAMILIES,settings=SETTINGS,sha256=sha(path),
             inner_folds={str(v):sorted(groups-{v}) for v in groups},features=sha(CACHE/"manifest.json")))
        del p,learner
    learner=deployment(key)
    for v in sorted(set(range(4))-groups):
        target=folder/f"predict_{v}.npz"
        if target.is_file():
            continue
        ix,ptr,base,pos=blend.design(groups,v)
        p=pool(np.column_stack((boundary_inputs(base,ptr),num[pos])),cat[pos])
        z=two_logits(learner,p)
        with target.with_suffix(".tmp").open("wb") as stream:
            np.savez_compressed(stream,sentence=ix,indptr=ptr,logits=z)
        target.with_suffix(".tmp").replace(target)
    print("fit",key,round(monotonic()-tic,1),flush=True)


def run(key):
    num,cat=archived_features()
    blend=Blend(FAMILIES)
    keys=[key] if key else [training_key(g) for n in (2,3,4) for g in combinations(range(4),n)]
    for k in keys:
        fit(blend,k,num,cat)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--key")
    run(cli.parse_args().key)
