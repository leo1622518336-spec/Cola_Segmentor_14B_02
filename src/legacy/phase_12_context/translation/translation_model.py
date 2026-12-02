"""Four work-disjoint ablations adding Wallis evidence to the released restored_boosted interval classifier."""
import argparse
from collections import defaultdict
import gc
import os
import pickle
import sys

from common_trans import AXIS,DATA,HERE,MODEL,ROOT,read,rows,sha,write
os.environ['PHASE12_THREADS']='1'
sys.path.insert(0,str(ROOT/'src/legacy/phase_12_decision'))
from boosted import classifier,outputs
from combine import training_key
from marginal_decode import Stage,COSTS,Sentence
from spans import layout
import numpy as np

RESTORED=ROOT/'checkpoints/phase_12_decision/restored_boosted'


def interval(gaps,start,end):
    edge=np.pad(gaps,((1,1),(0,0)))
    left,right=edge[start],edge[end]
    internal=np.r_[np.zeros((1,5),np.float32),np.cumsum(edge[:,:5],axis=0)]
    middle=internal[end]-internal[start+1]
    length=np.maximum(1,end-start-1)
    return np.column_stack((left[:,:6],right[:,:6],middle[:,:4],middle[:,0]/length,
                            np.minimum(left[:,0],right[:,0]),left[:,7],right[:,7])).astype(np.float32)


def material():
    lock=read(DATA/'alignment.json');path=DATA/'gap_evidence.npz'
    assert sha(path)==lock['evidence_sha256'] and sha(AXIS)==lock['hartel_sha256']
    with np.load(path,allow_pickle=False) as a:
        ptr=a['indptr'];mat=a['evidence'];ids=a['sentence']
        assert np.array_equal(ids,np.arange(len(ids)))
    return [mat[x:y] for x,y in zip(ptr,ptr[1:])]


class Extended:
    def __init__(self):
        self.gap=material(); self.choice=read(RESTORED/'fold0/choice.json')
        c=self.choice
        self.base=Stage(c['families'],True,frame=True,margin=True,punctuation=True,experts=True)

    def extract(self,key,held,mode):
        d=self.base.extract(key,held,mode)
        for i,x in d.items():
            s,e,_=layout(len(self.base.axis[i]['words']))
            d[i]=np.column_stack((x,interval(self.gap[i],s,e)))
        return d

    def fitting(self,fold):
        folder=MODEL/'restored_with_wallis'/('full' if fold is None else f'fold{fold}')
        folder.mkdir(parents=True,exist_ok=True)
        if (folder/('choice.json' if fold is None else 'predictions.npz')).exists():return
        groups=set(range(4)) if fold is None else set(range(4))-{fold}
        inner={}
        for v in sorted(groups):
            inner.update(self.extract(training_key(groups-{v}),v,'partial'))
        tree,info=classifier(self.base,inner)
        if fold is None:
            cost=float(np.median([read(folder.parent/f'fold{f}/choice.json')['cost'] for f in range(4)]));curve=[]
        else:
            by=defaultdict(lambda:np.zeros((len(COSTS),3)))
            dense={i:x for i,x in inner.items() if self.base.answers[i]['gold'] is not None}
            for i,p in outputs(tree,dense):
                a=self.base.answers[i];r=self.base.axis[i];unit=Sentence(r['text'],r['words']);gold=set(map(tuple,a['gold']))
                for k,cuts in enumerate(unit.decode(p[:,None]-np.array(COSTS))):
                    borders=[0,*cuts,unit.n];pred={(l+1,v) for l,v in zip(borders,borders[1:])}
                    by[r['work']][k]+=(len(pred&gold),len(pred),len(gold))
            curve=np.mean([2*z[:,0]/(z[:,1]+z[:,2]) for z in by.values()],axis=0).tolist()
            cost=COSTS[int(np.argmax(curve))]
            del dense
        treefile=folder/'probability.pkl';treefile.write_bytes(pickle.dumps(tree,protocol=5))
        source=RESTORED/('deployment_choice.json' if fold is None else f'fold{fold}/choice.json')
        c=read(source)
        assert c['train']==sorted(groups) and c['families']==self.choice['families']
        write(folder/'choice.json',dict(train=sorted(groups),source_model='restored_boosted',source_choice_sha256=sha(source),
              tree_sha256=sha(treefile),cost=cost,curve=curve,evidence_sha256=sha(DATA/'gap_evidence.npz'),**info))
        del inner;gc.collect()
        if fold is None:return
        outer=self.extract(training_key(groups),fold,False);pieces={}
        for i,p in outputs(tree,outer):
            r=self.base.axis[i];g=Sentence(r['text'],r['words']);cut,=g.decode((p-cost)[:,None]);z=np.zeros(g.n-1,bool)
            z[np.asarray(cut,dtype=int)-1]=True;pieces[i]=z
        ix=sorted(pieces);v=[pieces[i] for i in ix]
        tmp=folder/'predictions.partial.npz';np.savez_compressed(tmp,sentence=ix,indptr=np.r_[0,np.cumsum(list(map(len,v)))],cut=np.concatenate(v))
        tmp.replace(folder/'predictions.npz');print('locked',fold,cost,info,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('fold',nargs='*',default=['0','1','2','3']);a=parser.parse_args()
    m=Extended()
    for f in a.fold:m.fitting(None if f=='full' else int(f))
