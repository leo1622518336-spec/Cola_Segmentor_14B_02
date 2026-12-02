"""Update the span distribution to match boundary evidence with minimum change to its full-sentence prior."""
import argparse
from collections import defaultdict
from functools import lru_cache
import re
from common import DATA,HISTORY,MODEL,control_threads,read,rows,save,sha,surfaces
control_threads()
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logit

SPEC={"revision_projection":("prompt","revision"),"discourse_projection":("revision","restorer","edu"),
      "reader_projection":("revision","restorer","edu","instruction","copy"),
      "joint_reader_projection":("revision","restorer","edu","supervised"),
      "syntax_projection":("revision","restorer","edu","syntax_reader"),
      "syntax_joint_projection":("revision","restorer","edu","supervised","syntax_reader"),
      "full_reader_projection":("revision","restorer","edu","instruction","copy","supervised"),
      "specialist_projection":("revision","restorer","edu","mt5tuned"),
      "specialist_joint_projection":("revision","restorer","edu","instruction","copy","supervised","mt5pooled"),
      "dual_projection":("revision","restorer","edu","supervised","dualtuned"),
      "all_editor_projection":("restorer","edu","instruction","copy","supervised","mt5pooled","dualpooled")}
CANDIDATES=[(0.,"map",0.)]+[(v,m,c) for v in (.35,.75,1.) for m,c in
                             [("map",0.),("span",.36),("span",.42),("span",.48)]]
TEMP=.17


@lru_cache(maxsize=256)
def coords(n):
    b,a=np.tril_indices(n);return a,b+1


def distribution(energy,tilt,arcs=False):
    n=len(tilt)+1;start,end=coords(n)
    add=np.r_[0.,tilt,0.];lookup=np.zeros((n+1,n+1))
    lookup[start,end]=energy+add[end]
    left=np.zeros(n+1);right=np.zeros(n+1)
    for j in range(1,n+1):
        left[j]=np.logaddexp.reduce(left[:j]+lookup[:j,j])
        k=n-j;right[k]=np.logaddexp.reduce(lookup[k,k+1:]+right[k+1:])
    boundary=np.exp(np.minimum(0.,left[1:-1]+right[1:-1]-left[-1]))
    prob=np.exp(np.minimum(0.,left[start]+lookup[start,end]+right[end]-left[-1])) if arcs else None
    return left[-1],boundary,prob


def project(energy,target,initial):
    if not len(target):return np.empty(0)
    target=target.clip(.0001,.9999)
    def objective(tilt):
        normalizer,margin,_=distribution(energy,tilt)
        return normalizer-tilt@target,margin-target
    fit=minimize(objective,initial,jac=True,method="L-BFGS-B",bounds=[(-24.,24.)]*len(target),
                 options={"maxiter":28,"ftol":1e-11,"gtol":.00015,"maxcor":7})
    if not np.isfinite(fit.x).all():raise ValueError("Nonfinite interval reweighting")
    return fit.x


def decode(e,n):
    best=np.zeros(n+1);previous=np.zeros(n+1,dtype=int);cursor=0
    for j in range(1,n+1):
        value=best[:j]+e[cursor:cursor+j];k=int(value.argmax())
        best[j]=value[k];previous[j]=k;cursor+=j
    j=n;cuts=[]
    while previous[j]:
        j=previous[j];cuts.append(int(j))
    return cuts[::-1]


def features(sentence,energy,signal):
    n=len(sentence["words"]);p=distribution(energy,np.zeros(n-1))[1].clip(.0001,.9999)
    b=logit(p);distance=np.arange(1,n)
    mark=np.array([bool(re.search(r"[,;:.!?]",sentence["text"][a:c])) for (_,a),(c,_) in
                   zip(sentence["words"],sentence["words"][1:])],dtype=float)
    if not len(p):return p,np.empty((0,0))
    # Bounded transforms let distinct readers agree or conflict with each other and with the parent model.
    signal=np.asarray(signal,dtype=float)
    u=np.tanh(signal/4);q=2*p-1
    terms=[np.ones(n-1),b/5.,q,abs(q),mark,mark*q,distance/n,np.log1p(n)*np.ones(n-1)/4.,
           np.r_[1.,p[:-1]],np.r_[p[1:],1.],u,u*u,u*q[:,None],u*mark[:,None],
           np.vstack((np.zeros_like(u[:1]),u[:-1])),np.vstack((u[1:],np.zeros_like(u[:1])))]
    return b,np.column_stack(terms)


def train(rows_):
    x=np.vstack([r["x"] for r in rows_ if len(r["b"])])
    base=np.concatenate([r["b"] for r in rows_]);y=np.concatenate([r["y"] for r in rows_])
    counts=defaultdict(int)
    for r in rows_:counts[r["work"]]+=len(r["b"])
    w=np.concatenate([np.full(len(r["b"]),1/counts[r["work"]]) for r in rows_ if len(r["b"])])
    w/=w.sum()
    penalty=np.full(x.shape[1],.003);penalty[0]=.0008
    def objective(beta):
        z=base+x@beta
        return (w@(np.logaddexp(0,z)-y*z)+.5*penalty@(beta*beta),
                x.T@(w*(expit(z)-y))+penalty*beta)
    opt=minimize(objective,np.zeros(x.shape[1]),method="L-BFGS-B",jac=True,
                 options={"maxiter":160,"ftol":1e-10})
    if not np.isfinite(opt.fun):raise ValueError("Nonfinite boundary objective")
    return opt.x


def corrected(row,beta):
    if not len(row["b"]):return np.empty(0)
    shift=(row["x"]@beta).clip(-9,9)
    return project(row["e"],expit(row["b"]+shift),shift)


def potential(energy,tilt,choice):
    weight,mode,cost=choice;n=len(tilt)+1
    if not weight:return energy,0.
    v=tilt*weight
    if mode=="map":return energy+np.r_[0.,v,0.][coords(n)[1]],0.
    return distribution(energy,v,True)[2],cost


def spans(cuts,n):
    bounds=[0,*cuts,n]
    return {(a+1,b) for a,b in zip(bounds,bounds[1:])}


@lru_cache(maxsize=6)
def global_source(source):
    if source=="restorer":
        from restorer_signals import archived
        return archived()
    from instruct_signals import archive_of
    return archive_of({"edu":"edu_pauses","instruction":"instruct_pauses"}[source])


def observations(names,key,held,axis):
    ids=np.array([i for i,r in enumerate(axis) if r["fold"]==held])
    ptr=np.r_[0,np.cumsum([len(axis[i]["words"])-1 for i in ids])]
    sources=[]
    for name in names:
        if name in ("dualtuned","dualpooled"):
            from dual_editor import archived
            sources.append(archived(key,held,ids,ptr,joint=name=="dualpooled"))
        elif name in ("mt5tuned","mt5pooled"):
            from mt5_editor import archived
            sources.append(archived(key,held,ids,ptr,joint=name=="mt5pooled"))
        elif name in ("prompt","revision","copy","supervised","syntax_reader"):
            if name=="prompt":from prompt_signals import archived
            elif name=="revision":from revision_signals import archived
            elif name=="copy":from revision_joint import archived
            elif name=="syntax_reader":from syntax_reader import archived
            else:from joint_reader import archived
            sources.append(archived(key,held,ids,ptr))
        else:sources.append(global_source(name))
    return {i:np.column_stack([s[i] for s in sources]) for i in ids}


def collect(names,axis,answers,fold,held):
    directory=DATA/"work_risk_arcs"/("full" if fold is None else f"fold{fold}");p=directory/f"held{held}.npz"
    receipt=read(p.with_suffix(".json"));assert sha(p)==receipt["sha256"] and receipt["held"]==held
    assert str(held) not in receipt["key"]
    obs=observations(names,receipt["key"],held,axis)
    with np.load(p) as z:ids,ptr,prior=z["sentence"],z["indptr"],z["probability"]
    result=[]
    for i,l,r in zip(ids,ptr,ptr[1:]):
        s=axis[i];e=(prior[l:r].astype(float)-receipt["cost"])/TEMP
        b,x=features(s,e,obs[i]);n=len(s["words"])
        row=dict(i=int(i),work=s["work"],e=e,b=b,x=x,n=n)
        if held!=fold:
            ans=answers[i];assert ans["gold"] is not None and not ans["reuse"]
            ref=set(map(tuple,ans["gold"]));y=np.zeros(n-1)
            y[np.array([k-1 for j,k in ref if k<n],int)]=1
            row.update(y=y,ref=ref)
        result.append(row)
    return result


def fit(name,fold):
    root=MODEL/name;folder=root/("full" if fold is None else f"fold{fold}")
    stamp=folder/"choice.json";sheet=folder/"predictions.npz"
    if sheet.exists() or fold is None and (root/"deployment_choice.json").exists():return
    axis=surfaces();groups=[v for v in range(4) if v!=fold];names=SPEC[name]
    if not stamp.exists():
        answers=rows(HISTORY/"answers.jsonl");material={g:collect(names,axis,answers,fold,g) for g in groups}
        scores=defaultdict(lambda:np.zeros((len(CANDIDATES),3)))
        for v in groups:
            beta=train([r for g in groups if g!=v for r in material[g]])
            for r in material[v]:
                tilt=corrected(r,beta);n=r["n"]
                for j,cfg in enumerate(CANDIDATES):
                    value,cost=potential(r["e"],tilt,cfg);pred=spans(decode(value-cost,n),n)
                    scores[r["work"]][j]+=[len(pred&r["ref"]),len(pred),len(r["ref"])]
        counted=np.stack(list(scores.values()))
        metric=(2*counted[:,:,0]/counted[:,:,1:].sum(-1)).mean(0)
        beta=train([r for g in groups for r in material[g]])
        save(stamp,dict(parent="partition_neural",sources=names,groups=groups,coef=beta.tolist(),
             selected=CANDIDATES[int(metric.argmax())],inner_macro=metric.tolist(),candidates=CANDIDATES))
    cfg=read(stamp)
    if fold is None:
        save(root/"deployment_choice.json",cfg);return
    values=[];ids=[]
    for r in collect(names,axis,None,fold,fold):
        tilt=corrected(r,np.array(cfg["coef"]));e,c=potential(r["e"],tilt,cfg["selected"])
        bit=np.zeros(r["n"]-1,bool);bit[np.array(decode(e-c,r["n"]),int)-1]=True
        values.append(bit);ids.append(r["i"])
    tmp=sheet.with_suffix(".partial.npz")
    np.savez_compressed(tmp,sentence=ids,indptr=np.r_[0,np.cumsum(list(map(len,values)))],cut=np.concatenate(values))
    tmp.replace(sheet);print(name,fold,cfg["selected"],flush=True)


def fresh(text,name,fold,roman,provider=None):
    from neural_fusion import fresh as prior
    from predict import sentence_axes
    from external_intervals import evidence
    root=MODEL/name/("full" if fold is None else f"fold{fold}");cfg=read(root/"choice.json")
    rows=[dict(text=text[a:b],words=w) for a,b,w in sentence_axes(text,roman)]
    ws=[[r["text"][a:b] for a,b in r["words"]] for r in rows];key="".join(map(str,cfg["groups"]))
    obs=(provider or evidence)(cfg["sources"],ws,rows,key=key)
    def adjust(s,p,cost):
        i=int(s["sid"]);signal=np.column_stack([obs[k][i] for k in cfg["sources"]])
        e=(p.astype(np.float32).astype(float)-cost)/TEMP;b,x=features(s,e,signal)
        t=corrected(dict(b=b,x=x,e=e),np.array(cfg["coef"]))
        return potential(e,t,cfg["selected"])
    yield from prior(text,cfg["parent"],fold,roman,post_adjust=adjust)


def check():
    from itertools import product
    n=5;a,b=coords(n);rng=np.random.default_rng(43);e=rng.normal(size=len(a));t=rng.normal(size=n-1)
    z,p,arc=distribution(e,t,True);paths=[];bits=[]
    for v in product([0,1],repeat=n-1):
        intervals=spans([i+1 for i,x in enumerate(v) if x],n)
        paths.append([(j+1,k) in intervals for j,k in zip(a,b)]);bits.append(v)
    x=np.array(paths,float);v=np.array(bits,float);s=x@e+v@t
    np.testing.assert_allclose(z,np.logaddexp.reduce(s),atol=1e-12)
    np.testing.assert_allclose(np.exp(s-z)@v,p,atol=1e-12)
    np.testing.assert_allclose(np.exp(s-z)@x,arc,atol=1e-12)
    _,actual,_=distribution(e,project(e,p,np.zeros(n-1)))
    np.testing.assert_allclose(p,actual,atol=.0003)
    print("enumerated probability and recovered boundary expectations",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser();cli.add_argument("name",choices=["check",*SPEC])
    cli.add_argument("folds",nargs="*",default=["0","1","2","3","full"]);args=cli.parse_args();check()
    if args.name!="check":
        for f in args.folds:fit(args.name,None if f=="full" else int(f))
        sheets=[MODEL/args.name/f"fold{f}/predictions.npz" for f in range(4)]
        if all(s.is_file() for s in sheets):
            from evaluate import recount
            print(recount(sheets,args.name)["clean"],flush=True)
