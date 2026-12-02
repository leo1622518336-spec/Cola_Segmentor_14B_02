from pathlib import Path
import hashlib
import json
import os
import re

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
os.environ["KMP_BLOCKTIME"] = "0"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
DATA = ROOT/"data/local/phase_12_context/translation"
MODEL = ROOT/"checkpoints/phase_12_context/translation"
SOURCE = DATA/"sources"
AXIS = ROOT/"data/local/phase_11_small_model_colometry/hartel.jsonl"


def roman_enumeration(text):
    # Round periods after recurring Roman list labels, for instance I., II., III.,
    # differ from the full stop after a single date or number anywhere in prose.
    labels=set(re.findall(r"\b([IVXLCDM]{1,8})\.(?:\s+|$)",text))
    return {'I','II'}.issubset(labels) and len(labels)>=3


def read(p):
    return json.loads(p.read_bytes())


def write(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".partial.json")
    tmp.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)+"\n", encoding="utf8")
    tmp.replace(p)


def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):
            h.update(b)
    return h.hexdigest()


def rows(p=AXIS):
    with p.open(encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]
