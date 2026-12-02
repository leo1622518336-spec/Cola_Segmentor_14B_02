"""Independent, pinned DiscUT transfer; no changes to the LAMB experiments."""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
MODEL = ROOT / 'checkpoints/phase_12_context/discut_transfer'
REPORT = ROOT / 'results/phase_12_context/discut_transfer'
HISTORY = ROOT / 'data/local/phase_11_small_model_colometry'
SOURCE = Path(os.environ.get('DISCUT_SOURCE', str(ROOT / 'assets/phase_12_decision/discut')))
CACHE = Path(os.environ.get('DISCUT_CACHE', str(MODEL / 'prefix')))


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines() if line]


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.partial')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')
    tmp.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


@lru_cache(maxsize=1)
def protocol():
    return read(HERE / 'protocol.json')


@lru_cache(maxsize=1)
def source_lock():
    lock = read(SOURCE / 'source.json')
    assert lock['revision'] == protocol()['source_revision']
    assert lock['files']['model.safetensors']['sha256'] == protocol()['source_weights_sha256']
    for file, meta in lock['files'].items():
        assert sha(SOURCE / file) == meta['sha256'], file
    return lock

