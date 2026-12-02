"""Predict interval evidence from a punctuation restorer trained on independent patristic authors."""
from functools import lru_cache
import sys
from common import DATA, HERE, HISTORY, read, sha
import numpy as np


def archived(n):
    p=DATA.parent/"phase_12_prosody/punctuation/native_external_scores.npz"
    lock=read(p.with_suffix(".json"))
    assert sha(p)==lock["sha256"] and sha(HISTORY/"hartel.jsonl")==lock["text"]
    with np.load(p) as f:
        ix=f["sentence"];ptr=f["indptr"];lp=f["logp"]
    assert np.array_equal(ix,np.arange(n)) and len(lp)==ptr[-1]==125774
    return [lp[ptr[j]:ptr[j+1]] for j in ix]


@lru_cache(None)
def trained():
    sys.path.insert(1,str(HERE.parent/"phase_12_prosody"))
    from punct_model import load_model
    return load_model()


def scores(words_by_sentence):
    encoder, model = trained()
    from punct_text import logp_words
    flat=[w for s in words_by_sentence for w in s]
    if not flat:return []
    values=logp_words(flat,encoder,model)
    begin=0;result=[]
    for words in words_by_sentence:
        result.append(values[begin:begin+len(words)-1]);begin+=len(words)
    assert begin==len(flat)
    return result


def features(lp,start,end):
    joined=np.r_[0.,lp[:,0],0.]
    logcut=np.r_[0.,np.logaddexp(lp[:,1],lp[:,2]),0.]
    comma=np.r_[4.,lp[:,1]-lp[:,0],4.];strong=np.r_[4.,lp[:,2]-lp[:,0],4.]
    prefix=np.r_[0.,np.cumsum(joined)]
    internal=prefix[end]-prefix[start+1]
    return np.column_stack((comma[start],comma[end],strong[start],strong[end],
        np.maximum(-15,internal),np.maximum(-18,logcut[start]+logcut[end]+internal))).astype(np.float32)
