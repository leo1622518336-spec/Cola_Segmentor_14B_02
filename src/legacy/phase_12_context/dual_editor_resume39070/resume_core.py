"""Resume the original revision_pauses training loop at committed batch boundaries."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

SETTINGS = dict(epochs=3, lr=9e-5, weight_decay=.025, token_budget=650,
                seed_base=8619, draft_probability=.60, gold_probability=.73,
                flip_probability=.04, positive_printed_weight=1.15,
                positive_unprinted_weight=1.65, other_weight=1., clip_norm=1.,
                inference_passes=3, inference_token_budget=1550)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def cpu_copy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_copy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_copy(item) for item in value)
    return deepcopy(value)


def digest(value):
    """Stable state checksum, including tensor dtype/shape and exact bytes."""
    h = hashlib.sha256()
    def visit(item):
        if torch.is_tensor(item):
            t = item.detach().cpu().contiguous()
            h.update(b"tensor" + str(t.dtype).encode() + repr(tuple(t.shape)).encode())
            h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, dict):
            h.update(b"dict")
            for key in sorted(item, key=lambda x: (type(x).__name__, repr(x))):
                visit(key); visit(item[key])
        elif isinstance(item, (list, tuple)):
            h.update(type(item).__name__.encode() + str(len(item)).encode())
            for child in item:
                visit(child)
        else:
            h.update(type(item).__name__.encode() + repr(item).encode() + b"\0")
    visit(value)
    return h.hexdigest()


def atomic_torch(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    if os.name != "nt":
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def training_ids(key, axis, answers):
    groups = list(map(int, key))
    return [i for i, row in enumerate(axis) if row["fold"] in groups and not answers[i]["reuse"]
            and any(value in (0, 1) for value in answers[i]["y"])]


def batch_items(records, answers, batch, rng):
    # Keep the original RNG calls, order, dtypes, weights and labels verbatim.
    items = []; labels = []; weights = []
    for i in batch:
        r = records[i]; initial = r[2]
        y = np.array([-1 if v is None else v for v in answers[i]["y"]], dtype=np.int8)
        require(len(initial) == len(y) and np.isin(y, [-1, 0, 1]).all(), "Invalid label axis")
        valid = y >= 0; draft = initial.copy()
        if rng.random() < .60:
            learn = valid & (rng.random(len(y)) < .73); draft[learn] = y[learn] > 0
            noise = rng.random(len(y)) < .04; draft[noise] = ~draft[noise]
        items.append((r, draft)); labels.extend(y)
        weights.extend(np.where(y == 1, np.where(initial, 1.15, 1.65), 1.))
    return items, labels, weights


def update(model, optimizer, items, labels, weights):
    output = model(items); target = torch.tensor(labels, device=model.dev)
    known = target >= 0
    if not known.any():
        return None, 0
    term = F.binary_cross_entropy_with_logits(output[known], target[known].float(), reduction="none")
    w = torch.tensor(weights, device=model.dev, dtype=torch.float32)[known]
    loss = (term * w).sum() / w.sum()
    require(bool(torch.isfinite(loss)), "Nonfinite training loss")
    optimizer.zero_grad(set_to_none=True); loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters_to_fit().values(), 1.)
    require(bool(torch.isfinite(norm)), "Nonfinite gradient norm")
    optimizer.step()
    return float(loss.detach()), int(known.sum())


def rng_state(rng, device):
    return dict(numpy_generator=deepcopy(rng.bit_generator.state),
                torch_cpu=torch.get_rng_state().clone(),
                torch_cuda=[state.cpu().clone() for state in torch.cuda.get_rng_state_all()]
                if torch.device(device).type == "cuda" else [])


def restore_rng(state, rng, device):
    require(state["numpy_generator"]["bit_generator"] == rng.bit_generator.state["bit_generator"],
            "NumPy generator identity mismatch")
    rng.bit_generator.state = deepcopy(state["numpy_generator"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.device(device).type == "cuda":
        require(len(state["torch_cuda"]) == torch.cuda.device_count(), "CUDA RNG device count mismatch")
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    else:
        require(not state["torch_cuda"], "CUDA checkpoint cannot resume on CPU")


def snapshot(model, optimizer, rng):
    params = model.parameters_to_fit()
    return dict(parameters={name: parameter.detach().cpu().clone() for name, parameter in params.items()},
                gradients={name: None if parameter.grad is None else parameter.grad.detach().cpu().clone()
                           for name, parameter in params.items()},
                optimizer=cpu_copy(optimizer.state_dict()), rng=rng_state(rng, model.dev))


def restore_snapshot(model, optimizer, rng, saved):
    params = model.parameters_to_fit()
    require(list(saved["parameters"]) == list(params), "Trainable parameter order mismatch")
    require(set(saved["gradients"]) == set(params), "Gradient parameter names mismatch")
    with torch.no_grad():
        for name, parameter in params.items():
            value = saved["parameters"][name]
            require(value.shape == parameter.shape and value.dtype == parameter.dtype,
                    f"Parameter metadata mismatch: {name}")
            parameter.copy_(value)
            grad = saved["gradients"][name]
            if grad is not None:
                require(grad.shape == parameter.shape and grad.dtype == parameter.dtype,
                        f"Gradient metadata mismatch: {name}")
            parameter.grad = None if grad is None else grad.to(parameter.device).clone()
    # load_state_dict may retain CPU step tensors (all state tensors on CPU).
    # Preserve the supplied snapshot so repeated restoration cannot advance it.
    optimizer.load_state_dict(cpu_copy(saved["optimizer"]))
    # Restore RNG last: construction/load/validation must not advance the resumed stream.
    restore_rng(saved["rng"], rng, model.dev)


def load_checkpoint(path, identity, key, ids):
    envelope = torch.load(path, map_location="cpu", weights_only=True)
    require(set(envelope) == {"payload", "sha256"}, "Invalid checkpoint envelope")
    saved = envelope["payload"]
    require(digest(saved) == envelope["sha256"], "Checkpoint state checksum mismatch")
    require(saved["version"] == 1 and saved["identity"] == identity, "Run identity mismatch")
    require(saved["key"] == key and saved["ids"] == ids and saved["settings"] == SETTINGS,
            "Fit/settings/training-axis mismatch")
    epoch = saved["epoch"]; cursor = saved["next_batch"]
    require(type(epoch) is int and 0 <= epoch <= 3 and len(saved["history"]) == epoch,
            "Invalid checkpoint epoch/history")
    require(len(saved["plans"]) in (epoch, epoch + 1) and len(saved["plans"]) <= 3,
            "Invalid checkpoint batch plans")
    for plan in saved["plans"]:
        require(all(type(i) is int for batch in plan for i in batch), "Invalid batch indices")
        require(sorted(i for batch in plan for i in batch) == sorted(ids) and all(plan),
                "Batch plan does not exactly cover training IDs")
    if len(saved["plans"]) == epoch:
        require(cursor == 0 and saved["known_total"] == 0 and saved["loss_sum"] == 0,
                "Nonzero completed-epoch cursor")
    else:
        require(type(cursor) is int and 0 <= cursor <= len(saved["plans"][epoch]), "Invalid batch cursor")
    require(type(saved["steps"]) is int and saved["steps"] >= 0, "Invalid optimizer step count")
    return saved


class DeliberateInterruption(RuntimeError):
    """Used only by the CPU proof to model process loss."""


def train_resumable(model, key, axis, records, answers, checkpoint, identity, batch_function,
                    checkpoint_every=25, observer=None, interrupt_after=None):
    require(checkpoint_every >= 1, "Invalid checkpoint interval")
    ids = training_ids(key, axis, answers)
    require(ids, "Empty training split")
    rng = np.random.default_rng(8619 + int(key))
    if not Path(checkpoint).exists():
        torch.manual_seed(8619 + int(key)); model.reset()
    optimizer = torch.optim.AdamW(model.parameters_to_fit().values(), lr=9e-5, weight_decay=.025)
    state = dict(version=1, identity=identity, key=key, ids=ids, settings=SETTINGS,
                 epoch=0, next_batch=0, steps=0, history=[], plans=[], known_total=0, loss_sum=0)
    if Path(checkpoint).exists():
        saved = load_checkpoint(checkpoint, identity, key, ids)
        restore_snapshot(model, optimizer, rng, saved["state"])
        state = {k: v for k, v in saved.items() if k != "state"}

    def commit():
        payload = {**state, "state": snapshot(model, optimizer, rng)}
        atomic_torch(checkpoint, {"payload": payload, "sha256": digest(payload)})

    while state["epoch"] < 3:
        epoch = state["epoch"]
        model.train(); model.lm.eval()
        if len(state["plans"]) == epoch:
            state["plans"].append(batch_function(records, ids, rng, max_tokens=650))
            commit()
        for position in range(state["next_batch"], len(state["plans"][epoch])):
            batch = state["plans"][epoch][position]
            items, labels, weights = batch_items(records, answers, batch, rng)
            loss, known = update(model, optimizer, items, labels, weights)
            state["next_batch"] = position + 1
            if known:
                state["steps"] += 1
                state["loss_sum"] += loss * known; state["known_total"] += known
            if known and state["steps"] % checkpoint_every == 0:
                commit()
            if observer is not None and known:
                observer(model, optimizer, rng, loss, epoch, batch)
            if interrupt_after is not None and state["steps"] == interrupt_after:
                raise DeliberateInterruption(f"Simulated process loss after update {interrupt_after}")
        require(state["known_total"] > 0, "No known supervision in epoch")
        state["history"].append(state["loss_sum"] / state["known_total"])
        print("copied colon boundaries", key, epoch + 1, state["known_total"], state["history"][-1], flush=True)
        state.update(epoch=epoch + 1, next_batch=0, known_total=0, loss_sum=0)
        commit()
    return {**state, "state": snapshot(model, optimizer, rng)}
