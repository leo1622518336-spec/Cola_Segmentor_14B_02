"""Biaffine semi-Markov score over every span; globally normalized partial supervision."""
import math

from paths_local import DATA
from lattice import constraints,path_difference
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(1)


class SpanNetwork(nn.Module):
    def __init__(self,word_features=343,edge_features=476):
        super().__init__()
        self.word=nn.Sequential(nn.LayerNorm(word_features),nn.Linear(word_features,64),nn.GELU(),nn.Dropout(.16))
        self.context=nn.Sequential(nn.Linear(192,64),nn.GELU(),nn.Dropout(.14))
        self.word_norm=nn.LayerNorm(64)
        self.public=nn.Sequential(nn.LayerNorm(edge_features),nn.Linear(edge_features,56),nn.GELU(),nn.Dropout(.15))
        self.edge=nn.Sequential(nn.Linear(56+3*64+6,64),nn.GELU(),nn.Dropout(.18),nn.Linear(64,48),nn.LayerNorm(48))
        self.cut=nn.Linear(48,1)
        self.left=nn.Linear(48,20);self.right=nn.Linear(48,20)
        self.open=nn.Linear(48,24);self.close=nn.Linear(48,24)
        self.inside=nn.Linear(64,24);self.internal=nn.Linear(48,24,bias=False)
        self.length=nn.Embedding(32,24);self.scalar_length=nn.Linear(1,24,bias=False)
        self.arc=nn.Linear(24,1);self.class_adjust=nn.Parameter(torch.tensor(-.6))
        with torch.no_grad():
            self.cut.bias.fill_(-1.2);self.arc.bias.zero_();self.length.weight.normal_(0,.12)
            self.left.weight.mul_(.45);self.right.weight.mul_(.45)

    def forward(self,words,edges,lengths):
        b,n,_=words.shape;at=torch.arange(n+1,device=words.device)
        keep=at[:-1][None,:]<lengths[:,None]
        w=self.word(words)*keep[:,:,None];zero=w.new_zeros((b,1,w.shape[2]))
        earlier=torch.cat((zero,w[:,:-1]),1);later=torch.cat((w[:,1:],zero),1)
        w=self.word_norm(w+self.context(torch.cat((earlier,w,later),2)))*keep[:,:,None]
        l=torch.cat((zero,w),1);r=torch.cat((w,zero),1);ratio=at[None,:]/lengths[:,None]
        pos=torch.stack((at[None,:].expand(b,-1)==0,at[None,:]==lengths[:,None],ratio,
                         torch.log1p(lengths.float())[:,None].expand(-1,n+1)/4,
                         at[None,:].clamp(max=10).expand(b,-1)/10,(lengths[:,None]-at).clamp(0,10)/10),2)
        local=self.edge(torch.cat((l,r,l*r,self.public(edges),pos),2));unary=self.cut(local).squeeze(2)
        open_side=self.left(local);close_side=self.right(local)
        biaffine=(open_side@close_side.transpose(1,2))/math.sqrt(open_side.shape[-1])
        width=at[None,:]-at[:,None];denom=width.clamp(min=1).float()
        prefix=F.pad(self.inside(w).cumsum(1),(0,0,1,0))
        content=(prefix[:,None,:,:]-prefix[:,:,None,:])/denom[None,:,:,None]
        seam=F.pad(self.internal(local).cumsum(1),(0,0,1,0))
        density=(seam[:,:-1][:,None,:,:]-seam[:,1:][:,:,None,:])/(denom-1).clamp(min=1)[None,:,:,None]
        density=density*(width>1)[None,:,:,None]
        length_term=self.length(width.clamp(0,31))+self.scalar_length(torch.log1p(denom)[:,:,None])
        h=self.open(local)[:,:,None,:]+self.close(local)[:,None,:,:]+content+density+length_term[None]
        arc=biaffine+self.arc(F.gelu(h)).squeeze(3)
        inner=(at[None,:]>0)&(at[None,:]<lengths[:,None]);seam_score=unary*inner
        energy=arc+.5*(seam_score[:,:,None]+seam_score[:,None,:])
        return energy,unary


def objective(model,words,edges,labels,lengths,work_weight):
    energy,unary=model(words,edges,lengths);yy=labels.numpy();ll=lengths.numpy()
    valid,allowed,pos=constraints(yy,ll)
    nll,delta=path_difference(energy.detach().numpy(),ll,valid,allowed)
    path=(torch.from_numpy(delta)*energy).sum((1,2))
    path=path+(torch.from_numpy(nll)-path.detach())
    at=torch.arange(energy.shape[1]);internal=(at[None,:]>0)&(at[None,:]<lengths[:,None]);observed=(labels>=0)&internal
    known=observed.sum(1).clamp(min=1);path=path/known
    cut=(F.binary_cross_entropy_with_logits(unary,labels.clamp(min=0).float(),reduction='none')*observed).sum(1)/known
    width=at.numpy()[None,:]-at.numpy()[:,None]
    neg=(valid&~allowed)&(width[None]<=18)
    positive=torch.from_numpy(pos);negative=torch.from_numpy(neg)
    local=energy+model.class_adjust
    yes=(F.softplus(-local)*positive).sum((1,2))/positive.sum((1,2)).clamp(min=1)
    no=(F.softplus(local)*negative).sum((1,2))/negative.sum((1,2)).clamp(min=1)
    weight=work_weight*known.float().sqrt().clamp(max=7)
    loss=path+.22*cut+.10*(yes+no)
    return (weight*loss).sum()/weight.sum()
