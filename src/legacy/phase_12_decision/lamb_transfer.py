"""Use the modern Latin encoder on the 71 complete Hartel works, replaying exact cached inputs."""
from functools import lru_cache
import os
import sys
from common import DATA, HERE, ROOT, control_threads, read, rows, save, sha, surfaces, work_index
control_threads()
os.environ["HF_HUB_OFFLINE"]="1"
os.environ["TRANSFORMERS_OFFLINE"]="1"
import numpy as np
sys.path.extend([str(HERE.parent/"phase_8_method_review"),str(HERE.parent/"phase_2_local/c"),str(HERE.parent/"phase_1/trainer")])
EXPECTED = "6aa27a68103fc234d38ec9e0b451d65f8aee0bbe8d59d32b76ee90803d90c9aa"
OUT = ROOT / "assets/phase_8_method_review/LAMB/b67f4591bd77b45618b5b11fe2a4bb1731c9f716"


@lru_cache(None)
def load():
    from components import OffsetEncoder
    import torch
    torch.set_num_threads(int(os.environ.get("PHASE12_THREADS","1")))
    model=OffsetEncoder(OUT,EXPECTED)
    model.model.config.reference_compile=False
    return model


def encode_one(text,axis):
    if len(axis)==1:return np.zeros((0,1536),np.float32)
    records=[dict(word_id=i+1,start=a,end=b,text=text[a:b]) for i,(a,b) in enumerate(axis)]
    return load().encode(text,records)[0]


