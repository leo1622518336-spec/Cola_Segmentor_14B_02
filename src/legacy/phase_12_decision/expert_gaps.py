"""Keep the individual encoders' predictions available when estimating complete spans."""
import numpy as np
from combine import Blend
from span_blend import calibrate
from functools import lru_cache


@lru_cache(None)
def single(family):
    return Blend([family])


@lru_cache(None)
def weights(key,families):
    result=[]
    for family in families:
        w,b=calibrate(single(family),set(map(int,key)))
        result.append(dict(family=family,w=w.tolist(),bias=float(b)))
    return result


def score(matrix,cal,families):
    z=[]
    for spec in cal:
        j=tuple(families).index(spec["family"])
        branch=np.column_stack((matrix[:,0],matrix[:,1+2*j:3+2*j]))
        z.append(branch@np.array(spec["w"])+spec["bias"])
    return np.column_stack(z)


def span(start,end,z):
    w=z.shape[1]
    gap=np.vstack((np.zeros((1,w)),z,np.zeros((1,w))))
    edge=-np.logaddexp(0.,-gap);edge[[0,-1]]=0.
    prefix=np.vstack((np.zeros((1,w)),np.cumsum(np.logaddexp(0.,gap),axis=0)))
    inside=prefix[end]-prefix[start+1]
    logp=np.maximum(edge[start]+edge[end]-inside,-16.)
    return np.column_stack((logp,np.minimum(inside,10.),np.clip(gap[start],-8.,8.),
                            np.clip(gap[end],-8.,8.),np.max(logp,axis=1)-np.min(logp,axis=1))).astype(np.float32)
