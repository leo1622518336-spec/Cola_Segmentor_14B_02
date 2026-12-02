"""Release paths and checksum verification."""

import hashlib
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config"
LEGACY = ROOT / "src/legacy"
DECISION = LEGACY / "phase_12_decision"
CHECKPOINTS = ROOT / "checkpoints/phase_12_decision"
LOCAL = ROOT / "data/local"
HISTORY = LOCAL / "phase_11_small_model_colometry"
NAME = "dual_pair_replace_revision_projection"
SOURCES = ("dual_pair_mean", "restorer", "mt5pooled", "discut6")
GROUPS = tuple(range(4))


def add_legacy(directory=DECISION):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf8", newline="\n", dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            json.dump(value, output, ensure_ascii=False, indent=2, allow_nan=False)
            output.write("\n")
            output.close()
            temporary.replace(path)
        finally:
            output.close()
            temporary.unlink(missing_ok=True)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_files(entries, root=ROOT, *, checksums=True):
    missing, changed = [], []
    for name, details in entries.items():
        path = root / name
        if not path.is_file():
            missing.append(name)
        elif path.stat().st_size != details["bytes"] or (checksums and sha(path) != details["sha256"]):
            changed.append(name)
    if missing or changed:
        problems = [f"Missing {name}" for name in missing] + [f"Checksum mismatch {name}" for name in changed]
        raise ValueError("\n".join(problems))


def check_archive(*, include_local=False):
    archive = read(CONFIG / "artifacts.json")
    check_files(archive["archived"])
    sources = read(CONFIG / "source-code.json")
    for name, entry in sources.items():
        path = ROOT / name
        if not path.is_file() or sha(path) != entry["packaged_sha256"]:
            raise ValueError(f"Archived source changed: {name}")
    if include_local:
        check_files(archive["local_reproduction"])


def choice_path(fold):
    return CHECKPOINTS / NAME / f"fold{fold}/choice.json"
