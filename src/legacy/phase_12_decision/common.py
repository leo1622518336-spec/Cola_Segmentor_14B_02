"""Public sentence axes, historical fold definitions and optional auxiliary works."""
from pathlib import Path
from collections import defaultdict
import hashlib
import json
import os

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
HISTORY = ROOT / "data/local/phase_11_small_model_colometry"
AUX = ROOT / "data/local/phase_10_groth_full_appendix_global"
DATA = ROOT / "data/local/phase_12_decision"
MODEL = ROOT / "checkpoints/phase_12_decision"
REPORT = ROOT / "results/phase_12_decision"
PHIL = ROOT / "assets/phase_2_local_c/philberta"
BASE = ROOT / "checkpoints/phase_11_small_model_colometry"


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def auxiliary_works():
    return [w["work"] for w in read(AUX / "work_coverage.json")
            if w["part"] == 3 and w["edition"]["kind"] == "independent"]


def surfaces(auxiliary=False):
    public = rows(HISTORY / "hartel.jsonl")
    if auxiliary:
        for work in auxiliary_works():
            for s in rows(AUX / "works" / work / "sentences.jsonl"):
                public.append(dict(sid=s["sentence_id"], work=work, fold=-1, chapter=s["chapter"],
                                   text=s["text"], words=[(w["start"], w["end"]) for w in s["words"]]))
    return public


def work_index(sentences):
    groups = defaultdict(list)
    for i, s in enumerate(sentences):
        groups[s["work"]].append(i)
    return groups


def control_threads():
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = os.environ.get("PHASE12_THREADS", "2")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    os.environ.setdefault("KMP_BLOCKTIME", "0")
