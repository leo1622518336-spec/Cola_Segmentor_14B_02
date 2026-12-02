"""Reconstruct the fixed four incumbent arc probability sheets and verify their original paths."""
import argparse
import gc
import pickle

from paths_local import DATA,PREVIOUS,read,sha,write
from lattice import coords,decode
from boosted import outputs
from marginal_decode import Stage
import numpy as np


def generate(folds):
    folder=DATA/'witness_boosted';folder.mkdir(parents=True,exist_ok=True)
    stage=None
    for f in folds:
        path=folder/f'fold{f}.npz';lock=folder/f'fold{f}.json'
        if path.exists() and lock.exists():continue
        choice_file=PREVIOUS/f'fold{f}/choice.json';choice=read(choice_file)
        if stage is None:
            stage=Stage(choice['families'],choice['parallel'],frame=choice['frame'],margin=choice['margin'],
                        punctuation=choice['punctuation'],experts=bool(choice['experts']),extras=choice['sources'])
        key=''.join(map(str,choice['train']));learn=PREVIOUS/f'fold{f}/probability.pkl';assert sha(learn)==choice['tree_sha256']
        learner=pickle.loads(learn.read_bytes());outer=stage.extract(key,f,False)
        with np.load(PREVIOUS/f'fold{f}/predictions.npz') as expected:
            idx,ptr,cut=expected['sentence'],expected['indptr'],expected['cut']
        assert sorted(outer)==idx.tolist()
        arc_ptr=np.r_[0,np.cumsum([len(outer[i]) for i in idx])];arc=np.empty(arc_ptr[-1],np.float32);index=dict(zip(idx,range(len(idx))))
        for i,p in outputs(learner,outer):
            j=index[i];a,b=arc_ptr[j:j+2];arc[a:b]=p;l,r=ptr[j:j+2];n=r-l+1
            assert decode(arc[a:b]-choice['cost'],n)==(np.flatnonzero(cut[l:r])+1).tolist(),(f,i)
        tmp=path.with_suffix('.partial.npz');np.savez_compressed(tmp,sentence=idx,indptr=arc_ptr,posterior=arc);tmp.replace(path)
        write(lock,dict(cost=choice['cost'],choice_sha256=sha(choice_file),fixed_predictions_sha256=sha(PREVIOUS/f'fold{f}/predictions.npz'),
                  arc_sha256=sha(path),trees_sha256=sha(learn),all_decodes_identical=True,arcs=len(arc),sentences=len(idx)))
        print('verified witness_boosted',f,len(idx),len(arc),flush=True);del outer;gc.collect()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folds',nargs='*',type=int,default=list(range(4)));generate(p.parse_args().folds)
