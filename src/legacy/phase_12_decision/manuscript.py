"""Transfer the diplomatic sense-lines of Codex Bezae to unpunctuated Latin words."""
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

from common import DATA, HERE, HISTORY, MODEL, REPORT, ROOT, control_threads, read, save, sha, surfaces
control_threads()
import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(1, str(HERE.parent / "phase_12_prosody"))
from punct_corpus import grams, native_grams, norm
from punct_model import batch, load_model, predict_runs, quality, windows

SOURCE = ROOT / "assets/phase_12_decision/bezae"
OUT = MODEL / "bezae_lines"
EVIDENCE = REPORT / "bezae_lines"
ARCHIVE = DATA / "bezae_lines.npz"
REVISION = "e8178f122418ec215ab402b74ddf14b8f763f083"
PHASE = {"Matthew": "train", "Mark": "train", "Luke": "train", "John": "validation", "Acts": "test"}
EXPAND = {
    "ihs": "iesus", "ihm": "iesum", "ihu": "iesu",
    "ds": "deus", "di": "dei", "dm": "deum", "do": "deo",
    "dns": "dominus", "dms": "dominus", "dni": "domini", "dmi": "domini",
    "dmo": "domino", "dno": "domino", "dnm": "dominum", "dne": "domine", "dme": "domine",
    "sps": "spiritus", "spm": "spiritum", "spu": "spiritu", "spo": "spiritu",
    "xps": "christus", "xpm": "christum", "xpo": "christo", "xpi": "christi",
}


def events(node):
    if node.tag in {"note", "fw", "gap", "del", "surplus"} or node.get("type") == "margin":
        return
    if node.tag == "rdg" and node.get("type") != "orig":
        return
    if node.tag == "lb":
        if node.get("n") and node.get("rend") not in {"linerightmargin", "lineright", "centerJust", "rightJust"}:
            yield 2 if node.get("rend") == "hang" else 1
        return
    if node.tag == "w":
        word = norm("".join(node.itertext()).strip())
        if word:
            if any(v.get("type") == "nomSac" for v in node.iter("abbr")):
                word = EXPAND.get(word, word)
            yield word
        return
    for child in node:
        yield from events(child)


def transcription():
    tree = ET.parse(SOURCE / "Bezae-Latin.xml")
    for node in tree.iter():
        node.tag = node.tag.split("}")[-1]
    for book in tree.iter("div"):
        name = book.get("n")
        if book.get("type") != "book" or name not in PHASE:
            continue
        for chapter in book.iter("div"):
            if chapter.get("type") != "chapter":
                continue
            words, after = [], []
            for verse in chapter.findall("ab"):
                for token in events(verse):
                    if isinstance(token, str):
                        words.append(token)
                        after.append(0)
                    elif after:
                        after[-1] = max(after[-1], token)
                if len(words) >= 48:
                    yield name, verse.get("n"), words, after[:-1]
                    words, after = [], []
            if len(words) > 1:
                yield name, chapter.get("n") + "-end", words, after[:-1]


def corpus():
    native = native_grams()
    source = list(transcription())
    held = {g for book, _, words, _ in source if PHASE[book] != "train" for g in grams(words)}
    audit = defaultdict(Counter)
    records = []
    for book, section, words, labels in source:
        counts = audit[book]
        counts["text_blocks"] += 1
        if any(g in native for g in grams(words)):
            counts["excluded_shared_with_cyprian"] += 1
            continue
        if PHASE[book] == "train" and any(g in held for g in grams(words)):
            counts["excluded_shared_with_reserved_books"] += 1
            continue
        counts.update(blocks=1, words=len(words), gaps=len(labels), lines=sum(y > 0 for y in labels),
                      hanging_lines=labels.count(2))
        records.append((book, section, words, labels))
    assert records and all(audit[b]["blocks"] for b in PHASE)
    return records, {book: dict(counts) for book, counts in audit.items()}


def evaluate(net, runs):
    lp = np.concatenate(predict_runs(net, runs))
    y = np.concatenate([run[2] for run in runs])
    result = quality(lp, y)
    from sklearn.metrics import average_precision_score
    result["ap_any_manuscript_line"] = float(average_precision_score(y > 0, np.logaddexp(lp[:, 1], lp[:, 2])))
    return result


def train():
    torch.set_num_threads(1)
    torch.manual_seed(120188)
    rng = np.random.default_rng(120188)
    out = OUT / "manuscript.pt"
    OUT.mkdir(parents=True, exist_ok=True)
    encoder, net = load_model()
    records, audit = corpus()
    groups = defaultdict(list)
    for book, sid, words, tags in records:
        groups[PHASE[book]].append((sid, encoder.encode(words), np.asarray(tags, np.int64)))
    training = groups["train"]
    blocks = windows(training)
    opt = torch.optim.AdamW(net.parameters(), lr=.00055, weight_decay=.01)
    history = []
    best = float("inf")
    chosen = 0
    for epoch in range(1, 13):
        net.train()
        order = rng.permutation(len(blocks))
        for step in range(0, len(order), 28):
            positions = [blocks[i] for i in order[step:step + 28]]
            x, y = batch(training, positions)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(x).reshape(-1, 3), y.reshape(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.)
            opt.step()
        result = evaluate(net, groups["validation"])
        history.append(dict(epoch=epoch, negative_log_likelihood=result["nll"], ap=result["ap_any_manuscript_line"]))
        if result["nll"] < best - .0002:
            best = result["nll"]
            chosen = epoch
            torch.save(net.state_dict(), out)
        if epoch - chosen >= 3:
            break
    net.load_state_dict(torch.load(out, map_location="cpu", weights_only=True))
    check = evaluate(net, groups["test"])
    save(EVIDENCE / "source.json", dict(
        edition="Diplomatic Latin transcription of Cambridge University Library Nn.2.41 by IGNTP",
        source=f"https://github.com/itsee-birmingham/codex-bezae/tree/{REVISION}",
        interpretation="https://www.cambridge.org/core/books/abs/codex-bezae/senselines/4D554072760B582E4AEEBEB9793BDB3E",
        xml_sha256=sha(SOURCE / "Bezae-Latin.xml"), license="CC BY-NC-SA 3.0", phases=PHASE,
        classes=["no written line break", "written line", "hanging written line"], coverage=audit,
        exclusion="Entire external blocks sharing eight consecutive normalised words with any native work; training also excludes overlaps with both reserved biblical books",
        initialization=sha(MODEL.parent / "phase_12_prosody/punctuation/external.pt"),
        seed=120188, selected_epoch=chosen, validation_history=history, separate_acts=check, weights=sha(out)))
    print("manuscript", chosen, audit, check["ap_any_manuscript_line"], flush=True)


@lru_cache(None)
def trained():
    tag = read(EVIDENCE / "source.json")
    filename = OUT / "manuscript.pt"
    assert sha(filename) == tag["weights"]
    enc, net = load_model()
    net.load_state_dict(torch.load(filename, map_location="cpu", weights_only=True))
    return enc, net.eval()


def from_words(sentences):
    enc, net = trained()
    runs = [(str(i), enc.encode([norm(w) for w in words]), None) for i, words in enumerate(sentences)]
    return predict_runs(net, runs)


def export():
    public = surfaces()
    gaps = [len(s["words"])-1 for s in public]
    values = from_words([[s["text"][a:b] for a,b in s["words"]] for s in public])
    assert list(map(len, values)) == gaps
    np.savez_compressed(ARCHIVE, indptr=np.r_[0,np.cumsum(gaps)], lp=np.concatenate(values))
    save(ARCHIVE.with_suffix(".json"), dict(sha256=sha(ARCHIVE), text=sha(HISTORY/"hartel.jsonl"),
         gaps=sum(gaps), sentences=len(values), weights=read(EVIDENCE/"source.json")["weights"]))


if __name__ == "__main__":
    train()
    export()
