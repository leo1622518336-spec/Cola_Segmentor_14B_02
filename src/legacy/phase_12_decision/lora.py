"""Rank-eight query/value update shared by the readers."""
from math import sqrt
from torch import nn
import torch
from torch.nn import functional as F

RANK = 8

class AttentionAdapter(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.base=base
        self.down=nn.Parameter(torch.empty(RANK,base.in_features,device=base.weight.device))
        self.up=nn.Parameter(torch.empty(base.out_features,RANK,device=base.weight.device))
        self.reset()

    def reset(self):
        nn.init.kaiming_uniform_(self.down,a=sqrt(5))
        nn.init.zeros_(self.up)

    def forward(self,x):
        delta=F.linear(F.linear(x.float(),self.down),self.up)
        return self.base(x)+2*delta.to(x.dtype)
