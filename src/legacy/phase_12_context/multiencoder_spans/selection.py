"""Choose a decoder and checkpoint only from the three outer-training work groups."""
from collections import defaultdict
import argparse

from paths_local import DATA,HIST,MODEL,read,rows,sha,write
from lattice import coords,decode
import numpy as np

EPOCHS=(3,6)
POST_COSTS=(.27,.34,.41,.48,.55)
OPTIONS=[('posterior',x) for x in POST_COSTS]+[('energy',x) for x in (-.4,0.,.4)]
BLEND_WEIGHT=.20


def score_archive(key,epoch,held):return MODEL/('train_'+key)/f'scores_{epoch}_{held}.npz'


def open_scores(path):
    with np.load(path) as z:return {k:z[k] for k in z.files}


def inner_choice(fold):
    destination=MODEL/f'fold{fold}/choice.json'
    if destination.is_file():return read(destination)
    axis=rows(HIST/'hartel.jsonl');answers=rows(HIST/'answers.jsonl');groups=sorted(set(range(4))-{fold})
    curves={};source={}
    for epoch in EPOCHS:
        work=defaultdict(lambda:np.zeros((len(OPTIONS),3),dtype=np.int64))
        for held in groups:
            key=''.join(str(i) for i in groups if i!=held);path=score_archive(key,epoch,held);a=open_scores(path)
            source[path.name+'@'+key]=sha(path)
            for i,lo,hi in zip(a['sentence'],a['indptr'],a['indptr'][1:]):
                assert axis[i]['fold']==held
                gold=answers[i]['gold']
                if gold is None or answers[i]['reuse']:continue
                ref=set(map(tuple,gold));n=len(axis[i]['words']);bucket=work[axis[i]['work']]
                for k,(name,cost) in enumerate(OPTIONS):
                    cuts=decode(a[name][lo:hi]-cost,n);ends=[0,*cuts,n];pred={(s+1,e) for s,e in zip(ends,ends[1:])}
                    bucket[k]+=(len(ref&pred),len(pred),len(ref))
        curves[epoch]=np.mean([2*v[:,0]/(v[:,1]+v[:,2]) for v in work.values()],axis=0).tolist()
    epoch,k=max(((epoch,k) for epoch in EPOCHS for k in range(len(OPTIONS))),key=lambda x:curves[x[0]][x[1]])
    name,cost=OPTIONS[k];center=POST_COSTS[int(np.argmax(curves[epoch][:len(POST_COSTS)]))]
    lock=dict(fold=fold,trained=groups,epoch=epoch,decoder=name,cost=cost,posterior_center=center,blend_weight=BLEND_WEIGHT,
              curves=curves,options=OPTIONS,inner_model_archives=source)
    write(destination,lock);print('locked validation',fold,epoch,name,cost,'center',center,flush=True);return lock


def release(fold,combine=False):
    choice=inner_choice(fold);out=MODEL/f'fold{fold}';name='joint_predictions.npz' if combine else 'predictions.npz'
    target=out/name
    if target.is_file():return
    key=''.join(map(str,choice['trained']));file=score_archive(key,choice['epoch'],fold);scores=open_scores(file)
    if combine:
        p=DATA/'witness_boosted'/f'fold{fold}.npz';old=open_scores(p);inc=read(p.with_suffix('.json'))
        assert np.array_equal(scores['sentence'],old['sentence']) and np.array_equal(scores['indptr'],old['indptr'])
        utilities=old['posterior']-inc['cost']+BLEND_WEIGHT*(scores['posterior']-choice['posterior_center'])
    else:utilities=scores[choice['decoder']]-choice['cost']
    axis=rows(HIST/'hartel.jsonl');gaps=[]
    for i,lo,hi in zip(scores['sentence'],scores['indptr'],scores['indptr'][1:]):
        n=len(axis[i]['words']);cuts=decode(utilities[lo:hi],n);v=np.zeros(n-1,bool);v[np.asarray(cuts,int)-1]=True;gaps.append(v)
    tmp=target.with_suffix('.partial.npz');np.savez_compressed(tmp,sentence=scores['sentence'],indptr=np.r_[0,np.cumsum(list(map(len,gaps)))],cut=np.concatenate(gaps));tmp.replace(target)
    print('exported',name,fold,len(gaps),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('fold',nargs='*',type=int,default=list(range(4)));p.add_argument('--joint',action='store_true');args=p.parse_args()
    for f in args.fold:release(f,args.joint)
