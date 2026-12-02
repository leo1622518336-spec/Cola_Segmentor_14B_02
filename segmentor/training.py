"""Fine-tune the released boundary readers with the original whole-work groups."""

from itertools import combinations
import os

from .assets import verify
from .files import CONFIG, GROUPS, HISTORY, LEGACY, ROOT, add_legacy, check_files, read, sha, write


def accepted_groups(reader):
    sizes = {"qwen": (2,), "mt5": (1, 2, 3), "discut": (2, 3)}[reader]
    return {"".join(map(str, groups)) for size in sizes for groups in combinations(GROUPS, size)}


def train_reader(reader, key):
    if key not in accepted_groups(reader):
        raise ValueError(f"Use one of these group combinations for {reader}: {', '.join(sorted(accepted_groups(reader)))}")
    data = read(CONFIG / "artifacts.json")["local_reproduction"]
    check_files({f: data[f] for f in (f"{HISTORY.relative_to(ROOT).as_posix()}/{name}"
                                     for name in ("hartel.jsonl", "answers.jsonl", "folds.json"))})
    verify((reader,))
    add_legacy()
    from common import control_threads

    control_threads()
    from filelock import FileLock
    from .raw import cuda_device

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if reader == "qwen" and os.name != "nt":
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    device = cuda_device()
    out = ROOT / "runs" / reader
    out.mkdir(parents=True, exist_ok=True)
    with FileLock(str(out / "fit.lock"), timeout=0):
        if reader == "qwen":
            fit_qwen(key, out)
        elif reader == "mt5":
            fit_mt5(key, out)
        else:
            fit_discut(key, out, device)
    print(f"Training outputs in {out.relative_to(ROOT)}")


def fit_qwen(key, out):
    add_legacy(LEGACY / "phase_12_context/dual_editor_resume39070")
    from common import rows, surfaces
    from dual_editor import Reader, record
    from qwen_scoring import batches, infer
    from qwen_source import BASE
    import resume_core as core
    import numpy as np
    import torch

    torch.set_default_dtype(torch.float32)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    code = LEGACY / "phase_12_context/dual_editor_resume39070/resume_core.py"
    identity = dict(axis=sha(HISTORY / "hartel.jsonl"), answers=sha(HISTORY / "answers.jsonl"),
                    source=sha(BASE / "source.json"), torch=str(torch.__version__), numpy=np.__version__,
                    device=torch.cuda.get_device_name(), training_code=sha(code))
    axis = surfaces()
    answers = rows(HISTORY / "answers.jsonl")
    model = Reader()
    records = [record(model, row) for row in axis]
    folder = out / f"train_{key}"
    folder.mkdir(exist_ok=True)
    weight, receipt = folder / "adapter.pt", folder / "training.json"
    if receipt.exists():
        saved = read(receipt)
        if saved["identity"] != identity or saved["weights"] != sha(weight):
            raise ValueError(f"Existing Qwen fit differs from this run in {folder}")
        model.restore(weight)
    else:
        result = core.train_resumable(model, key, axis, records, answers, folder / "resume.pt", identity, batches)
        core.atomic_torch(weight, {name: p.detach().cpu() for name, p in model.parameters_to_fit().items()})
        write(receipt, {"groups_used": list(map(int, key)), "epochs": 3, "loss": result["history"],
                        "updates": result["steps"], "weights": sha(weight), "identity": identity})
        del result
        (folder / "resume.pt").unlink(missing_ok=True)
    for held in sorted(set(GROUPS) - set(map(int, key))):
        ids = [i for i, row in enumerate(axis) if row["fold"] == held]
        predicted = infer(model, records, ids)
        temporary = folder / f"predict_{held}.partial.npz"
        np.savez_compressed(temporary, sentence=ids,
                            indptr=np.r_[0, np.cumsum([len(predicted[i]) for i in ids])],
                            values=np.vstack([predicted[i] for i in ids]))
        temporary.replace(folder / f"predict_{held}.npz")


def fit_mt5(key, out):
    from common import rows, surfaces
    import mt5_editor

    mt5_editor.OUT = out
    axis = surfaces()
    answers = rows(HISTORY / "answers.jsonl")
    model = mt5_editor.Editor()
    records = [mt5_editor.tokenize(model, row) for row in axis]
    mt5_editor.train(model, key, records, axis, answers)
    mt5_editor.export(model, key, records, axis)


def fit_discut(key, out, device):
    add_legacy(LEGACY / "phase_12_context/discut_transfer")
    import paths_discut

    paths_discut.MODEL = out
    paths_discut.CACHE = out / "prefix"
    paths_discut.REPORT = out
    from data_discut import Corpus
    from experiment import cache, export, fit
    from model_discut import configure

    device = configure(device.type)
    cache(device)
    corpus = Corpus()
    variant = "last1_uniform"
    fit(corpus, key, variant, device, stop_epoch=6)
    for held in sorted(set(GROUPS) - set(map(int, key))):
        export(corpus, variant, key, 6, held, device)
