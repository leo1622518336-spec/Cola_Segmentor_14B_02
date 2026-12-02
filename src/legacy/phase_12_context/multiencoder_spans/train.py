"""Work-disjoint fits, checkpoint exports and continuous scores for every supplied sentence."""
import argparse
from collections import Counter
from itertools import combinations
import os
import time

from paths_local import DATA,HIST,HERE,MODEL,read,rows,sha,write
from lattice import coords,posterior
from network import SpanNetwork,objective
import numpy as np
import torch

SAVE=(3,6)
KEYS=[''.join(map(str,s)) for k in (2,3) for s in combinations(range(4),k)]


class Corpus:
    def __init__(self):
        self.axis=rows(HIST/'hartel.jsonl');self.answers=rows(HIST/'answers.jsonl');self.ptr=np.load(DATA/'ptr.npy')
        self.gptr=self.ptr-np.arange(len(self.ptr));self.words=np.load(DATA/'word.npy',mmap_mode='r');self.edges=np.load(DATA/'edge.npy',mmap_mode='r')
        self.lens=np.diff(self.ptr);self.folds=np.array([r['fold'] for r in self.axis]);self.labels=[];self.known=[]
        for i,(s,a) in enumerate(zip(self.axis,self.answers)):
            assert s['sid']==a['sid'];y=np.array([-1 if v is None else int(v) for v in a['y']],np.int8)
            assert len(y)==self.lens[i]-1
            self.labels.append(y);self.known.append(0 if a['reuse'] else int((y>=0).sum()))
        self.known=np.array(self.known)

    def weights(self,idx):
        counts=Counter()
        for i in idx:counts[self.axis[i]['work']]+=self.known[i]
        scale=np.median(list(counts.values()))
        return {w:float(np.clip(np.sqrt(scale/v),.30,2.8)) for w,v in counts.items()}

    def batches(self,idx,rng=None):
        idx=np.asarray(idx);lens=self.lens[idx].astype(float)
        if rng is not None:lens+=rng.uniform(-3.2,3.2,len(idx))
        order=idx[np.argsort(lens,kind='stable')];groups=[];part=[];maximum=0
        for i in order:
            next_n=max(maximum,int(self.lens[i]))
            if part and (len(part)>=28 or (len(part)+1)*(next_n+1)**2>37000):
                groups.append(part);part=[];maximum=0
            part.append(int(i));maximum=max(maximum,int(self.lens[i]))
        if part:groups.append(part)
        if rng is not None:rng.shuffle(groups)
        return groups

    def bundle(self,ids,teachers=None):
        lens=self.lens[ids].astype(np.int64);n=max(lens);b=len(ids)
        words=np.zeros((b,n,self.words.shape[1]),np.float32);edges=np.zeros((b,n+1,self.edges.shape[1]),np.float32)
        labels=np.full((b,n+1),-1,np.int8);weight=np.ones(b,np.float32)
        for j,i in enumerate(ids):
            k=lens[j];a,z=self.ptr[i:i+2];u,v=self.gptr[i:i+2]
            words[j,:k]=self.words[a:z];edges[j,1:k]=self.edges[u:v]
            if teachers is not None:
                labels[j,0]=labels[j,k]=1;labels[j,1:k]=self.labels[i];weight[j]=teachers[self.axis[i]['work']]
        return tuple(map(torch.from_numpy,(words,edges,labels,lens,weight)))


def save_model(path,model):
    temp=path.with_suffix('.temp.pt');torch.save(model.state_dict(),temp);temp.replace(path)


def load_model(key,epoch):
    folder=MODEL/('train_'+key);m=SpanNetwork();p=folder/f'epoch_{epoch}.pt'
    if (folder/'training.json').exists():assert sha(p)==read(folder/'training.json')['weights'][str(epoch)]
    m.load_state_dict(torch.load(p,map_location='cpu',weights_only=True));return m.eval()


def export(model,c,key,epoch,fold):
    folder=MODEL/('train_'+key);dest=folder/f'scores_{epoch}_{fold}.npz'
    if dest.exists():return
    idx=np.flatnonzero(c.folds==fold);ptr=np.r_[0,np.cumsum(c.lens[idx]*(c.lens[idx]+1)//2)]
    out1=np.empty(ptr[-1],np.float32);out2=np.empty_like(out1);index=dict(zip(idx,range(len(idx))))
    model.eval()
    with torch.inference_mode():
        for batch in c.batches(idx):
            w,e,_,lens,_=c.bundle(batch);energy,_=model(w,e,lens);energy=energy.numpy()
            _,post=posterior(energy,lens.numpy())
            for j,i in enumerate(batch):
                p,q=ptr[index[i]:index[i]+2];l,r=coords(c.lens[i]);out1[p:q]=energy[j,l,r];out2[p:q]=post[j,l,r]
    temp=dest.with_suffix('.partial.npz');np.savez_compressed(temp,sentence=idx,indptr=ptr,energy=out1,posterior=out2);temp.replace(dest)


def fit(c,key):
    folder=MODEL/('train_'+key);folder.mkdir(parents=True,exist_ok=True);groups=list(map(int,key));excluded=sorted(set(range(4))-set(groups))
    epochs=(read(MODEL/'full/choice.json')['epoch'],) if len(groups)==4 else SAVE
    idx=np.flatnonzero(np.isin(c.folds,groups)&(c.known>0));workweights=c.weights(idx)
    lock=folder/'training.json';t0=time.monotonic()
    if not lock.exists():
        seed=19337;torch.manual_seed(seed);rng=np.random.default_rng(seed);model=SpanNetwork()
        optim=torch.optim.AdamW(model.parameters(),lr=.0014,weight_decay=.012);log=[];saved={}
        for epoch in range(1,max(epochs)+1):
            model.train()
            for pg in optim.param_groups:pg['lr']=.0014*(.78 if epoch>=4 else 1.)*(.74 if epoch>=6 else 1.)
            losses=[]
            for batch in c.batches(idx,rng):
                w,e,y,l,wt=c.bundle(batch,workweights);optim.zero_grad(set_to_none=True)
                loss=objective(model,w,e,y,l,wt);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.0);optim.step();losses.append(float(loss.detach()))
            log.append(float(np.mean(losses)));print('fit',key,epoch,round(log[-1],4),round(time.monotonic()-t0,1),flush=True)
            if epoch in epochs:
                p=folder/f'epoch_{epoch}.pt';save_model(p,model);saved[str(epoch)]=sha(p)
        write(lock,dict(groups=groups,train_works=sorted(workweights),eligible_sentences=len(idx),observed_seams=int(c.known[idx].sum()),seed=seed,
              epochs=list(epochs),losses=log,weights=saved,feature_sha256=sha(DATA/'features.json'),protocol_sha256=sha(HERE/'protocol.json'),
              architecture_sha256=sha(HERE/'network.py'),lattice_sha256=sha(HERE/'lattice.py')))
    for epoch in epochs:
        model=load_model(key,epoch)
        for f in excluded:export(model,c,key,epoch,f)
    print('exported',key,round(time.monotonic()-t0,1),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('keys',nargs='*',default=KEYS);args=p.parse_args();corpus=Corpus()
    for key in args.keys:fit(corpus,key)
