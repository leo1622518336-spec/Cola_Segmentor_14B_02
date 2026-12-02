"""A strict work-disjoint refit of the incumbent tree with neural interval probabilities."""
import argparse
from collections import defaultdict
import gc
import pickle

from paths_local import HIST,HERE,MODEL,PREVIOUS,read,rows,sha,write
from lattice import coords,decode
from selection import inner_choice,open_scores,score_archive
from boosted import classifier,outputs
from marginal_decode import COSTS,Stage
import numpy as np


def columns(energy,p,n):
    a,b=coords(n);cut=np.bincount(b,weights=p,minlength=n+1);cut[0]=cut[-1]=1.
    cut=np.clip(cut,0.,1.);prefix=np.r_[0,np.cumsum(cut)];unknown=np.r_[0,np.cumsum(np.log1p(-np.minimum(cut,.999999)))]
    lp=np.clip(p,1e-6,1-1e-6);sum_cut=prefix[b]-prefix[a+1]
    return np.column_stack((p,np.log(lp)-np.log1p(-lp),energy,cut[a],cut[b],sum_cut,
                            np.exp(np.maximum(-25,unknown[b]-unknown[a+1])),
                            np.minimum(cut[a],cut[b]))).astype(np.float32)


def append(stage,key,held,mode,epoch):
    d=stage.extract(key,held,mode);a=open_scores(score_archive(key,epoch,held));lookup=dict(zip(a['sentence'],range(len(a['sentence']))))
    for i,x in d.items():
        j=lookup[i];lo,hi=a['indptr'][j:j+2];n=len(stage.axis[i]['words'])
        d[i]=np.column_stack((x,columns(a['energy'][lo:hi],a['posterior'][lo:hi],n)))
    return d


def select_cost(learner,inner,stage):
    by=defaultdict(lambda:np.zeros((len(COSTS),3),np.int64));dense={i:x for i,x in inner.items() if stage.answers[i]['gold'] is not None}
    for i,p in outputs(learner,dense):
        s=stage.axis[i];n=len(s['words']);gold=set(map(tuple,stage.answers[i]['gold']))
        for j,cost in enumerate(COSTS):
            cc=decode(p-cost,n);edges=[0,*cc,n];pred={(s+1,e) for s,e in zip(edges,edges[1:])};by[s['work']][j]+=(len(gold&pred),len(pred),len(gold))
    curve=np.mean([2*v[:,0]/(v[:,1]+v[:,2]) for v in by.values()],axis=0);return COSTS[int(np.argmax(curve))],curve.tolist()


def fit(fold,fit_only=False):
    folder=MODEL/'learned_fusion'/('full' if fold is None else f'fold{fold}');folder.mkdir(parents=True,exist_ok=True)
    lock=folder/'choice.json';prediction=folder/'predictions.npz'
    if prediction.is_file() or ((fold is None or fit_only) and lock.is_file()):return
    choicepath=PREVIOUS/('deployment_choice.json' if fold is None else f'fold{fold}/choice.json');base=read(choicepath);groups=base['train']
    neural=read(MODEL/'full/choice.json') if fold is None else inner_choice(fold);epoch=neural['epoch'];assert groups==neural['trained']
    stage=Stage(base['families'],base['parallel'],frame=base['frame'],margin=base['margin'],punctuation=base['punctuation'],experts=bool(base['experts']),extras=base['sources'])
    tree=folder/'probability.pkl'
    if lock.is_file():
        cfg=read(lock);assert sha(tree)==cfg['tree_sha256'];learner=pickle.loads(tree.read_bytes());cost=cfg['cost']
    else:
        inner={};inner_files={}
        for v in groups:
            k=''.join(str(i) for i in groups if i!=v);inner_files[str(v)]=sha(score_archive(k,epoch,v));inner.update(append(stage,k,v,'partial',epoch))
        learner,info=classifier(stage,inner,base.get('work_balance',False));cost,curve=select_cost(learner,inner,stage)
        tree.write_bytes(pickle.dumps(learner,protocol=5));write(lock,dict(train=groups,epoch=epoch,cost=cost,cost_curve=curve,tree_sha256=sha(tree),source_choice_sha256=sha(choicepath),
                            inner_archives=inner_files,registration=sha(HERE/'fusion_protocol.json'),**info));del inner;gc.collect()
    if fold is not None and not fit_only:
        key=''.join(map(str,groups));outer=append(stage,key,fold,False,epoch);pieces={}
        for i,p in outputs(learner,outer):
            n=len(stage.axis[i]['words']);cut=np.zeros(n-1,bool);cut[np.asarray(decode(p-cost,n),int)-1]=True;pieces[i]=cut
        ix=sorted(pieces);values=[pieces[i] for i in ix];temp=prediction.with_suffix('.partial.npz')
        np.savez_compressed(temp,sentence=ix,indptr=np.r_[0,np.cumsum(list(map(len,values)))],cut=np.concatenate(values));temp.replace(prediction)
    print('refitted',fold,cost,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('fold',nargs='*',default=['0','1','2','3']);p.add_argument('--fit-only',action='store_true');args=p.parse_args()
    for f in args.fold:fit(None if f=='full' else int(f),args.fit_only)
