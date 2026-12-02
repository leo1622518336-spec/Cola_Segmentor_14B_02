"""Read plain Latin and apply the four released fold configurations."""

import gc
from itertools import combinations
import os

from .assets import PROFILES, verify
from .files import CHECKPOINTS, LEGACY, SOURCES, add_legacy, check_archive, choice_path, read, sha, write


DISCUT = LEGACY / "phase_12_context/discut_transfer"


def cuda_device():
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Connect a CUDA GPU with bfloat16 support and use a CUDA build of PyTorch.")
    return torch.device("cuda")


def qwen_pair_scores(rows, groups):
    from dual_editor import Reader, record
    from qwen_scoring import infer
    from qwen_source import BASE, source
    import numpy as np

    reader = Reader().eval()
    try:
        records = [record(reader, row) for row in rows]
        ids = list(range(len(rows)))
        base_hash = sha(BASE / "source.json")
        scores = []
        for pair in combinations(groups, 2):
            key = "".join(map(str, pair))
            folder = CHECKPOINTS / "dual_editor" / f"train_{key}"
            receipt = read(folder / "training.json")
            if (receipt["groups_used"] != list(pair) or receipt["source"] != base_hash
                    or receipt["weights"] != sha(folder / "adapter.pt")):
                raise ValueError(f"Unexpected Qwen adapter for work groups {key}")
            reader.restore(folder / "adapter.pt")
            scores.append(infer(reader, records, ids))
        return [np.mean([values[i] for values in scores], axis=0) for i in ids]
    finally:
        del reader
        source.cache_clear()


def discut_scores(rows, key, device):
    add_legacy(DISCUT)
    from data_discut import record
    from experiment import canonical, load, window_logits
    from model_discut import prefix_model
    import numpy as np
    import torch

    records = [record(row["text"], row["words"]) for row in rows]
    prefix = prefix_model().to(device)
    with torch.inference_mode():
        features = []
        for row in records:
            hidden = []
            for tokens in row["ids"]:
                ids, mask = canonical(tokens, device)
                hidden.append(prefix(ids, attention_mask=mask).last_hidden_state[0, :len(tokens)].cpu().numpy().copy())
            features.append(hidden)
        del prefix
        model = load("last1_uniform", key, 6, device)
        scores = []
        for row, hidden in zip(records, features):
            logits = [window_logits(model, block, tokens, device) for block, tokens in zip(hidden, row["ids"])]
            scores.append(np.asarray([logits[window][offset] for window, offset in row["mapping"][1:]], np.float32))
    return scores


def predict_file(input_path, output, fold, roman):
    # Use the original string for all character offsets, including CRLF inputs.
    with input_path.open(encoding="utf-8-sig", newline="") as stream:
        text = stream.read()
    if input_path.resolve() == output.resolve():
        raise ValueError("Choose a separate file for the prediction output.")
    add_legacy()
    from common import control_threads

    control_threads()
    add_legacy(LEGACY / "phase_11_small_model_colometry")
    from prose import sentence_axes

    axes = sentence_axes(text, roman)
    if any(len(words) > 1 for _, _, words in axes):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        device = cuda_device()
        check_archive()
        verify(PROFILES, checksums=False)
        records = segment(text, fold, roman, device)
    else:
        records = [{"start": start, "end": end, "text": text[start:end], "words": words,
                    "cut_after": [], "segments": [text[start:end]], "logit": []} for start, end, words in axes]
    original = [(row["start"], row["end"], [tuple(word) for word in row["words"]]) for row in records]
    if original != axes or any("".join(row["segments"]) != text[row["start"]:row["end"]] for row in records):
        raise ValueError("The segmentation changed the input coordinates or characters")
    write(output, {"model": "Segmentor_14B_02", "fold": fold, "sentences": records})
    print(f"Segmented {len(records)} sentences into {sum(len(r['segments']) for r in records)} cola")


def segment(text, fold, roman, device):
    import boundary_projection as decoder
    from .files import NAME

    choice = read(choice_path(fold))
    groups = [g for g in range(4) if g != fold]
    if choice["groups"] != groups or tuple(choice["sources"]) != SOURCES:
        raise ValueError(f"Wrong checkpoint scope for fold {fold}")

    def compute(names, _, rows, key):
        from mt5_editor import fresh as mt5
        from restorer_signals import fresh as restorer
        import torch

        if tuple(names) != SOURCES or key != "".join(map(str, groups)):
            raise ValueError("The decoder requested a different reader configuration")
        dual = qwen_pair_scores(rows, groups)
        gc.collect()
        torch.cuda.empty_cache()
        restored = restorer(rows)
        edited = mt5(rows, key, joint=True)
        gc.collect()
        torch.cuda.empty_cache()
        return {"dual_pair_mean": dual, "restorer": restored, "mt5pooled": edited,
                "discut6": discut_scores(rows, key, device)}

    return list(decoder.fresh(text, NAME, fold, roman, provider=compute))
