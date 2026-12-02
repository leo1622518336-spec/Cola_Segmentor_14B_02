"""Compare an interval with the best complete alternative segmentation from each source of evidence."""
import numpy as np
from scipy.special import expit


def features(x,start,end,n):
    # The first three columns are separately calibrated log odds of a complete span.
    # The fourth is the direct signed ridge score, calibrated only inside the meta learner.
    experts=np.column_stack((expit(x[:,:3]),expit(4*x[:,3]-1.1)))
    experts[end-start>18,3]=experts[end-start>18,0]
    rewards=experts-.38
    width=rewards.shape[1]
    score=np.full((n+1,n+1,width),-np.inf)
    score[start,end]=rewards
    left=np.full((n+1,width),-np.inf);left[0]=0.
    right=np.full_like(left,-np.inf);right[-1]=0.
    soft_left=left.copy();soft_right=right.copy()
    temperature=.15
    for j in range(1,n+1):
        left[j]=np.max(left[:j]+score[:j,j],axis=0)
        k=n-j
        right[k]=np.max(score[k,k+1:]+right[k+1:],axis=0)
        soft_left[j]=np.logaddexp.reduce(soft_left[:j]+score[:j,j]/temperature,axis=0)
        soft_right[k]=np.logaddexp.reduce(score[k,k+1:]/temperature+soft_right[k+1:],axis=0)
    margin=left[start]+rewards+right[end]-left[-1]
    marginal=soft_left[start]+rewards/temperature+soft_right[end]-soft_left[-1]
    return np.column_stack((np.maximum(margin,-3.),margin>-1e-7,np.maximum(marginal,-15.))).astype(np.float32)
