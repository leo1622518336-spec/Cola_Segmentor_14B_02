"""Expose punctuation and copying odds from both histories of the Latin mT5 restorer to the span model."""
from common import DATA,HISTORY,read,sha,surfaces
import numpy as np


def evidence(x):
    x=x.astype(np.float32)
    # Each history scores comma, strong pause, sentence end, any punctuation, and the next word.
    odds=np.column_stack((x[:,0]-x[:,4],x[:,1]-x[:,4],x[:,3]-x[:,4],
                          x[:,5]-x[:,9],x[:,6]-x[:,9],x[:,8]-x[:,9]))
    return np.clip(odds,-16.,16.)


def archived():
    root=DATA/"mt5_latin";path=root/"gap.npy";meta=read(root/"manifest.json")
    assert sha(path)==meta["arrays"]["gap.npy"] and sha(HISTORY/"hartel.jsonl")==meta["axis"]
    values=evidence(np.load(path))
    ptr=np.r_[0,np.cumsum([len(r["words"])-1 for r in surfaces()])]
    assert ptr[-1]==values.shape[0]==meta["gaps"]
    return [values[a:b] for a,b in zip(ptr,ptr[1:])]


def fresh(rows):
    from mt5_pauses import encode_rows,source
    try:
        return [evidence(pair[1]) for pair in encode_rows(rows)]
    finally:
        source.cache_clear()


def interval(values,start,end):
    from expert_gaps import span
    return span(start,end,values)
