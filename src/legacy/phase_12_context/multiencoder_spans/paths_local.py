import hashlib
import json
import os
from pathlib import Path
import sys

for variable in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','PHASE12_THREADS'):
    os.environ[variable]='1'
os.environ['OMP_WAIT_POLICY']='PASSIVE'
os.environ['KMP_BLOCKTIME']='0'
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
DECISION=HERE.parents[1]/'phase_12_decision'
DATA=ROOT/'data/local/phase_12_context/multiencoder_spans'
MODEL=ROOT/'checkpoints/phase_12_context/multiencoder_spans'
HIST=ROOT/'data/local/phase_11_small_model_colometry'
AUX=ROOT/'data/local/phase_10_groth_full_appendix_global'
NATIVE=ROOT/'data/local/phase_12_context'
EXT=ROOT/'data/local/phase_12_decision'
PREVIOUS=ROOT/'checkpoints/phase_12_decision/witness_boosted'
sys.path.insert(1,str(DECISION))


def read(p):return json.loads(p.read_bytes())


def rows(p):
    with p.open(encoding='utf8') as stream:return [json.loads(line) for line in stream if line.strip()]


def write(p,obj):
    p.parent.mkdir(exist_ok=True,parents=True)
    temp=p.with_suffix('.partial.json')
    temp.write_text(json.dumps(obj,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n',encoding='utf8')
    temp.replace(p)


def sha(p):
    digest=hashlib.sha256()
    with p.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''):digest.update(chunk)
    return digest.hexdigest()
