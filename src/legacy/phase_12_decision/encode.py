"""Encode public text with a frozen PhilBERTa, keeping contextual and attention evidence."""
import argparse
import os
from common import DATA, PHIL, control_threads, save, sha, surfaces, work_index

control_threads()
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

REP_LAYERS = (7, 11)
ATTN_LAYERS = (3, 6, 9, 11)  # zero-based attention blocks
ATT_WIDTH = len(ATTN_LAYERS) * 12 * 4


def windows(s, tokenizer):
    words = s["words"]
    # 16 words of context on each side of a long-sentence chunk. Assign each
    # word (and the gap following it) to one and only one central chunk.
    pending = [(a, min(a + 80, len(words))) for a in range(0, len(words), 80)]
    while pending:
        a, b = pending.pop(0)
        lo, hi = max(a - 16, 0), min(b + 16, len(words))
        shift = words[lo][0] if lo else 0
        end = words[hi - 1][1] if hi < len(words) else len(s["text"])
        enc = tokenizer(s["text"][shift:end], return_offsets_mapping=True, verbose=False)
        if len(enc.input_ids) > 512:
            if b - a < 2:
                raise ValueError(f"Single word exceeds encoder window in {s['sid']}")
            mid = (a + b) // 2
            pending[0:0] = [(a, mid), (mid, b)]
            continue
        offs = np.asarray(enc.offset_mapping)
        align = []
        for p, q in words[lo:hi]:
            ids = np.flatnonzero((offs[:, 1] > p - shift) & (offs[:, 0] < q - shift)
                                 & (offs[:, 0] < offs[:, 1]))
            if not len(ids):
                raise ValueError(f"Unmapped word at {s['sid']}:{p}")
            align.append(ids)
        yield a, b, lo, enc.input_ids, align


def attention_features(attn, left, right, length):
    # At each gap, retain the adjacent token links and the mean attention
    # across the nearest three tokens on each side, in both directions.
    out = []
    for block in ATTN_LAYERS:
        h = attn[block]
        near_left = np.maximum(1, left[:, None] - np.arange(3))
        near_right = np.minimum(length - 2, right[:, None] + np.arange(3))
        t = near_left[:, :, None]
        u = near_right[:, None, :]
        out.extend([h[:, left, right].T, h[:, right, left].T,
                    h[:, t, u].mean(axis=(-1,-2)).T, h[:, u, t].mean(axis=(-1,-2)).T])
    return np.concatenate(out, axis=1)


def extract_work(sentences, model, tokenizer, device, batch_size=8):
    word_ptr = np.r_[0, np.cumsum([len(s["words"]) for s in sentences])]
    gap_ptr = word_ptr - np.arange(len(word_ptr))
    vectors = np.zeros((word_ptr[-1], 1536), dtype=np.float16)
    links = np.zeros((gap_ptr[-1], ATT_WIDTH), dtype=np.float16)
    chunks = [(i, *win) for i, s in enumerate(sentences) for win in windows(s, tokenizer)]
    chunks.sort(key=lambda c: len(c[4]))
    with torch.inference_mode():
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start:start + batch_size]
            ids = torch.full((len(batch), max(len(c[4]) for c in batch)), tokenizer.pad_token_id)
            for j, c in enumerate(batch):
                ids[j, :len(c[4])] = torch.as_tensor(c[4])
            ids = ids.to(device)
            out = model(input_ids=ids, attention_mask=ids.ne(tokenizer.pad_token_id),
                        output_hidden_states=True, output_attentions=True)
            layers = torch.cat([out.hidden_states[k] for k in REP_LAYERS], dim=-1).cpu().numpy()
            att = {k: out.attentions[k].cpu().numpy() for k in ATTN_LAYERS}
            for j, (i, a, b, lo, token_ids, align) in enumerate(batch):
                for w in range(a, b):
                    vectors[word_ptr[i] + w] = layers[j, align[w-lo]].mean(axis=0)
                stop = min(b, len(sentences[i]["words"]) - 1)
                if a < stop:
                    left = np.asarray([align[w-lo][-1] for w in range(a, stop)])
                    right = np.asarray([align[w-lo+1][0] for w in range(a, stop)])
                    links[gap_ptr[i]+a:gap_ptr[i]+stop] = attention_features(
                        {k: v[j] for k, v in att.items()}, left, right, len(token_ids))
    return vectors, links, word_ptr


def load_encoder():
    torch.set_num_threads(int(os.environ.get("PHASE12_THREADS", 2)))
    tokenizer = AutoTokenizer.from_pretrained(PHIL, local_files_only=True, use_fast=True)
    model = AutoModel.from_pretrained(PHIL, local_files_only=True, attn_implementation="eager",
                                      add_pooling_layer=False).eval()
    return model, tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--auxiliary", action="store_true")
    parser.add_argument("--work", nargs="*")
    args = parser.parse_args()
    import time
    tic = time.monotonic()
    public = surfaces(auxiliary=args.auxiliary)
    model, tokenizer = load_encoder()
    out_dir = DATA / "philberta"
    out_dir.mkdir(parents=True, exist_ok=True)
    save(out_dir / "encoder.json", dict(model_sha256=sha(PHIL / "model.safetensors"),
         tokenizer_sha256=sha(PHIL / "tokenizer.json"), layers=REP_LAYERS, attention_blocks=ATTN_LAYERS,
         program_sha256=sha(__import__("pathlib").Path(__file__)), floattype="float16 storage, float32 inference"))
    for work, idx in work_index(public).items():
        path = out_dir / (work + ".npz")
        if path.exists() or (args.work and work not in args.work):
            continue
        print("encoding",work, len(idx),flush=True)
        records = [public[j] for j in idx]
        v, h, ptr = extract_work(records, model, tokenizer, "cpu")
        with path.with_suffix(".tmp").open("wb") as f:
            np.savez(f, vector=v, attention=h, word_ptr=ptr, sid=np.array([s["sid"] for s in records]))
        path.with_suffix(".tmp").replace(path)
        print(work, len(records), len(v), round(time.monotonic() - tic, 1), flush=True)


if __name__ == "__main__":
    main()
