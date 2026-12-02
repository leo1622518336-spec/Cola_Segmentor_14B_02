import numpy as np
import torch

def batches(records,ids,rng=None,max_tokens=1550):
    lengths=np.array([len(records[i][0])+sum(len(w)+1 for w in records[i][1]) for i in ids])
    ordering=lengths+rng.uniform(-10,10,len(ids)) if rng is not None else lengths
    idx=np.asarray(ids)[np.argsort(ordering,kind="stable")]
    groups=[];batch=[];width=0
    for i in idx:
        r=records[i];size=len(r[0])+sum(len(w)+1 for w in r[1])
        if batch and max(width,size)*(len(batch)+1)>max_tokens:
            groups.append(batch);batch=[];width=0
        width=max(width,size);batch.append(int(i))
    if batch:groups.append(batch)
    if rng is not None:rng.shuffle(groups)
    return groups

@torch.inference_mode()
def infer(model,records,ids):
    model.eval();out={}
    for batch in batches(records,ids):
        drafts=[records[i][2] for i in batch];ptr=np.r_[0,np.cumsum(list(map(len,drafts)))]
        passes=[]
        for it in range(3):
            values=model([(records[i],d) for i,d in zip(batch,drafts)]).float().cpu().numpy()
            passes.append(values)
            drafts=[values[a:b]>0 for a,b in zip(ptr,ptr[1:])]
        z=np.column_stack(passes)
        for i,a,b in zip(batch,ptr,ptr[1:]):out[i]=z[a:b].copy()
    return out
