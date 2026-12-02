"""Exact semi-Markov normalizer and its arc marginals, including partly observed partitions."""
from functools import lru_cache
import numpy as np


@lru_cache(maxsize=256)
def coords(n):
    end,start=np.tril_indices(n)
    return start,end+1


def constraints(labels,lengths):
    count=labels.shape[1]
    at=np.arange(count);width=at[None,:]-at[:,None]
    valid=(width[None]>0)&(at[None,None,:]<=lengths[:,None,None])
    def interior(which):
        pre=np.pad(np.cumsum(which,axis=1),((0,0),(1,0)))
        return pre[:,None,:-1]-pre[:,1:,None]
    no_cut=interior(labels==1)==0
    both=(labels[:,:,None]!=0)&(labels[:,None,:]!=0)
    compatible=valid&no_cut&both
    certified=compatible&(interior(labels<0)==0)&(labels[:,:,None]==1)&(labels[:,None,:]==1)
    return valid,compatible,certified


def posterior(energy,lengths,allowed=None):
    n=energy.shape[-1]-1;batch=np.arange(len(lengths))
    if allowed is None:
        pos=np.arange(n+1);allowed=(pos[None,:]>pos[:,None])[None]&((pos[None,:]<=lengths[:,None])[:,None])
    values=np.where(allowed,energy,-1.e6).astype(np.float64,copy=False)
    front=np.full((len(batch),n+1),-1.e6);back=front.copy();front[:,0]=0.;back[batch,lengths]=0.
    for j in range(1,n+1):front[:,j]=np.logaddexp.reduce(front[:,:j]+values[:,:j,j],axis=1)
    for i in range(n-1,-1,-1):
        b=np.logaddexp.reduce(values[:,i,i+1:]+back[:,i+1:],axis=1)
        back[:,i]=np.where(i<lengths,b,back[:,i])
    z=front[batch,lengths]
    log_probability=front[:,:,None]+values+back[:,None,:]-z[:,None,None]
    marginal=(np.exp(np.clip(log_probability,-83.,0.))*allowed).astype(np.float32)
    return z.astype(np.float32),marginal


def path_difference(scores,lengths,yes,no):
    free,post=posterior(scores,lengths,yes);observed,matched=posterior(scores,lengths,no)
    return free-observed,post-matched


def decode(arc,n):
    score=np.asarray(arc).reshape(-1);start,end=coords(n)
    if len(score)!=len(start):raise ValueError('Expected one score for every ordered word interval')
    offset=np.r_[0,np.cumsum(np.arange(1,n+1))];best=np.zeros(n+1);prev=np.zeros(n+1,dtype=int)
    for j in range(1,n+1):
        s=best[:j]+score[offset[j-1]:offset[j]];k=int(np.argmax(s));best[j]=s[k];prev[j]=k
    cuts=[];p=int(prev[n])
    while p>0:cuts.append(p);p=int(prev[p])
    return cuts[::-1]
