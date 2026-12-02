"""Paths, integrity checks, surface words, and the De lapsis chapter split."""

from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import unicodedata


ROOT = Path(__file__).resolve().parents[4]
DATA = ROOT / "data/local/phase_1"
DERIVED = DATA / "derived"
RUN = Path(__file__).resolve().parent
MODELS = ROOT / "checkpoints/phase_1"
EXT = ROOT / "assets"
BERT_REVISION = "9059203ef18c6f284ef4524e15e325cfab567472"
BERT = EXT / "latin-bert" / BERT_REVISION
STANZA = EXT / "stanza-resources"
RESOURCES = EXT / "phase_1_resources.json"
REQUIREMENTS = RUN.parent / "setup/requirements-win-cp310.lock"
MANIFEST = DATA / "frozen_manifest.json"
SPLIT = DERIVED / "lapsis/chapter_split.json"
SEED = 20261119
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
METHODS = ("untrained", "punctuation_rule", "text_head", "syntax_head")
KEY_COLUMNS = ("work_id", "sentence_id", "left_word_id", "right_word_id")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_bytes())


def read_rows(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def write_text(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    target = path.with_name(path.name + ".tmp")
    target.write_bytes(content.encode("utf-8"))
    target.replace(path)


def write_json(path, value):
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_rows(path, rows):
    write_text(path, "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":"),
                                         allow_nan=False) + "\n" for row in rows))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rooted(path):
    resolved = (ROOT / path).resolve()
    check(resolved.is_relative_to(ROOT), f"Outside project root: {resolved}")
    return resolved


def relative(path):
    return rooted(path).relative_to(ROOT).as_posix()


def fingerprint(path):
    return {"path": relative(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def verify(artifacts):
    for record in artifacts:
        path = rooted(record["path"])
        check(path.stat().st_size == record["bytes"], f"Size mismatch: {path}")
        check(sha256(path) == record["sha256"], f"SHA-256 mismatch: {path}")


def verify_open_corpus():
    manifest = read_json(MANIFEST)
    check(manifest["version"] == "phase-1-corpus-v1", "Unexpected corpus version")
    check(manifest["state"] == "frozen_verified_subset", "Corpus is not ready")
    allowed = manifest["training"]["files"] + manifest["test_public"]["files"] + manifest["sources"]
    check(all(not rooted(record["path"]).is_relative_to(DATA / "sealed_dominica")
              for record in allowed), "Sealed test file in open-source manifest sections")
    verify(allowed)
    check(manifest["training"]["sentences"] == relative(DATA / "lapsis/sentences.jsonl") and
          manifest["training"]["positions"] == relative(DATA / "lapsis/positions.jsonl") and
          manifest["test_public"]["sentences"] == relative(DATA / "dominica/sentences.jsonl"),
          "Unexpected corpus roles")
    return manifest, [record["path"] for record in allowed]


def check_models():
    records = [r for r in read_json(RESOURCES)
               if rooted(r["path"]).is_relative_to(BERT) or rooted(r["path"]).is_relative_to(STANZA)]
    paths = {rooted(r["path"]) for r in records}
    required = {BERT / name for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors")}
    required.update(STANZA / name for name in (
        "resources.json", "la/tokenize/proiel.pt", "la/pos/proiel_nocharlm.pt",
        "la/lemma/proiel_nocharlm.pt", "la/depparse/proiel_nocharlm.pt", "la/pretrain/conll17.pt",
    ))
    check(required <= paths, "Incomplete Latin BERT or Stanza resources")
    verify(records)
    return [fingerprint(RESOURCES), fingerprint(REQUIREMENTS), *records]


def offline(run_name):
    """Run under a fresh, in-project cache namespace with Python network attempts denied."""
    cache = RUN / "runtime_cache" / run_name
    for name in ("TMP", "TEMP", "HF_HOME", "TORCH_HOME", "XDG_CACHE_HOME"):
        folder = cache / name.lower()
        folder.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(folder)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      STANZA_RESOURCES_DIR=str(STANZA), TOKENIZERS_PARALLELISM="false",
                      OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    attempts = []

    def deny_network(event, args):
        if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto", "socket.gethostbyname"}:
            attempts.append(event)
            raise RuntimeError("Network disabled for Phase 1")

    sys.addaudithook(deny_network)
    return attempts


def surface_words(content):
    return [{"word_id": number, "text": match.group(), "start": match.start(), "end": match.end()}
            for number, match in enumerate(WORD.finditer(content), 1)]


def check_sentence_index(sentences, work_id):
    seen = set()
    for sentence in sentences:
        sid = sentence["sentence_id"]
        words = sentence["words"]
        rebuilt = surface_words(sentence["text"])
        check(sentence["work_id"] == work_id and sid not in seen and bool(words), sid)
        check(rebuilt == [{key: w[key] for key in rebuilt[0]} for w in words], f"Word offsets: {sid}")
        check(all(w["work_start"] == sentence["start"] + w["start"] and
                  w["work_end"] == sentence["start"] + w["end"] for w in words), f"Work offsets: {sid}")
        seen.add(sid)


def key(row):
    return tuple(row[column] for column in KEY_COLUMNS)


def sentence_keys(sentences):
    return [(s["work_id"], s["sentence_id"], i, i + 1)
            for s in sentences for i in range(1, len(s["words"]))]


def check_labels(labels, sentences, bounds, *, training):
    """Rebuild source-derived targets without trusting the positions file as its own proof."""
    check([key(row) for row in labels] == sentence_keys(sentences), "Missing or misordered label positions")
    sentence_by_id = {s["sentence_id"]: s for s in sentences}
    by_word = {}
    for row in bounds:
        sid = row["start_sentence_id"]
        words = sentence_by_id[sid]["words"]
        first, last = row["first_word_id"], row["last_word_id"]
        check(sid == row["end_sentence_id"] and 1 <= first <= last <= len(words), f"Span: {row['id']}")
        check(row["work_span"] == [words[first - 1]["work_start"], words[last - 1]["work_end"]],
              f"Span offsets: {row['id']}")
        check(bool(row["pdf_pages"]) and row["number"] >= 1, f"Source provenance: {row['id']}")
        for position in range(first, last + 1):
            check((sid, position) not in by_word, f"Overlapping gold spans: {sid}")
            by_word[sid, position] = row

    for row in labels:
        sid = row["sentence_id"]
        left = by_word.get((sid, row["left_word_id"]))
        right = by_word.get((sid, row["right_word_id"]))
        sources, target = [], None
        if left is not None and right is not None:
            if left["id"] == right["id"]:
                sources, target = [left["id"]], 0
            elif (right["number"] == left["number"] + 1 and
                  int(right["id"].rsplit("-", 1)[1]) == int(left["id"].rsplit("-", 1)[1]) + 1):
                sources, target = [left["id"], right["id"]], 1
        correct_label = target is not None
        check(row["source_ids"] == sources and row["target"] == target and row["label_mask"] is correct_label,
              f"Source/target mismatch: {key(row)}")
        check(row["chapter"] == sentence_by_id[sid]["chapter"] and
              row["score_mask"] is (correct_label and not row["duplicate_mask"]), f"Invalid mask: {key(row)}")
        if training:
            check(row["duplicate_mask"] is False, f"Unexpected training duplicate mask: {key(row)}")


def check_complete(records, labels, sentences):
    counts = {s["sentence_id"]: len(s["words"]) for s in sentences}
    by_sentence = defaultdict(list)
    for label in labels:
        by_sentence[label["sentence_id"]].append(label)
    seen = set()
    for row in records:
        sid, spans = row["sentence_id"], row["spans"]
        check(sid not in seen and sid in counts and spans, f"Complete sentence list: {sid}")
        seen.add(sid)
        gold_gaps = by_sentence[sid]
        check(all(r["score_mask"] for r in gold_gaps), f"Non-scorable gap in complete sentence: {sid}")
        cuts = [r["left_word_id"] for r in gold_gaps if r["target"] == 1]
        expected = [[left + 1, right] for left, right in zip([0, *cuts], [*cuts, counts[sid]])]
        check(spans == expected, f"Complete spans and targets conflict: {sid}")


def training_inputs(manifest):
    train = manifest["training"]
    sentences = read_rows(rooted(train["sentences"]))
    labels = read_rows(rooted(train["positions"]))
    bounds = read_rows(DATA / "lapsis/boundaries.jsonl")
    types = read_rows(DATA / "lapsis/boundaries_with_types.jsonl")
    ledger = read_rows(DATA / "lapsis/source_ledger.jsonl")
    complete = read_rows(DATA / "lapsis/complete_sentences.jsonl")
    check_sentence_index(sentences, "lapsis")
    check_labels(labels, sentences, bounds, training=True)
    check_complete(complete, labels, sentences)
    check(len(types) == len(bounds) and all(all(t[k] == v for k, v in b.items()) for t, b in zip(types, bounds)),
          "The two training boundary views disagree")
    check([r["id"] for r in ledger if r["status"] == "verified"] == [r["id"] for r in bounds],
          "Training source ledger does not agree with the verified boundary view")
    counts = Counter(r["target"] for r in labels)
    stats = dict(chapters=len({s["chapter"] for s in sentences}), sentences=len(sentences),
                 words=sum(len(s["words"]) for s in sentences), verified=len(bounds), positions=len(labels),
                 numbered=sum(r["number"] is not None for r in ledger),
                 quotations=sum(r["number"] is None for r in ledger), positive=counts[1], negative=counts[0],
                 masked=counts[None], score_enabled=sum(r["score_mask"] for r in labels),
                 complete_sentences=len(complete), statuses=dict(Counter(r["status"] for r in ledger)))
    check(stats == train["stats"], "Training coverage counts differ from the frozen manifest")
    return sentences, labels, ledger, stats


def normalized_word(word):
    return unicodedata.normalize("NFKC", word).casefold().replace("v", "u").replace("j", "i")


def repeated_chapters(sentences, ledger):
    """Find identical seven-word stretches and eight-word stretches with one edit."""
    chapter_words = defaultdict(list)
    for sentence in sentences:
        chapter_words[sentence["chapter"]].extend(normalized_word(w["text"]) for w in sentence["words"])
    signatures = defaultdict(dict)
    for chapter, words in chapter_words.items():
        for length in (7, 8):
            for start in range(len(words) - length + 1):
                stretch = tuple(words[start:start + length])
                keys = (stretch,) if length == 7 else (stretch[:i] + stretch[i + 1:] for i in range(length))
                for signature in keys:
                    matches = signatures[signature].setdefault(chapter, {})
                    matches.setdefault(length, [start + 1, start + length])

    links = {}
    for signature, chapters in signatures.items():
        ids = sorted(chapters)
        for offset, first in enumerate(ids):
            for second in ids[offset + 1:]:
                links.setdefault((first, second), {})["normalized_word_window"] = {
                    "shared_words": signature,
                    "chapter_word_spans": [list(chapters[first].values())[0], list(chapters[second].values())[0]],
                }

    citations = defaultdict(set)
    for row in ledger:
        if row["status"] == "quotation_unsegmented":
            for citation in row["citation"]:
                citations[re.sub(r"[^\w]", "", citation.casefold())].add(row["chapter"])
    for citation, chapters in sorted(citations.items()):
        ids = sorted(chapters)
        for offset, first in enumerate(ids):
            for second in ids[offset + 1:]:
                links.setdefault((first, second), {}).setdefault("same_citation", []).append(citation)

    components = [{chapter} for chapter in sorted(chapter_words)]
    for first, second in links:
        a = next(group for group in components if first in group)
        b = next(group for group in components if second in group)
        if a is not b:
            a.update(b)
            components.remove(b)
    return [tuple(sorted(group)) for group in components], links


def make_split(sentences, labels, ledger):
    groups, links = repeated_chapters(sentences, ledger)
    total_chapters = sum(map(len, groups))
    total_positions = Counter(s["chapter"] for s in labels)
    chapter_counts = defaultdict(Counter)
    for row in labels:
        chapter_counts[row["chapter"]][{None: "masked", 0: "negative", 1: "positive"}[row["target"]]] += 1
    rng = random.Random(SEED)
    best = None
    picked = None
    for _ in range(4096):
        rng.shuffle(groups)
        current = []
        for group in groups:
            current.extend(group)
            if len(current) >= total_chapters:
                break
            count = sum(total_positions[c] for c in current)
            objective = (abs(Fraction(len(current), total_chapters) - Fraction(1, 5)),
                         abs(Fraction(count, len(labels)) - Fraction(1, 5)), tuple(sorted(current)))
            if best is None or objective < best:
                best, picked = objective, objective[2]
    check(picked is not None, "Cannot split connected chapters")
    calibration = list(picked)
    training = sorted(set(chapter_counts) - set(calibration))
    check(all(set(group) <= set(training) or set(group) <= set(calibration) for group in groups),
          "A repeated passage crosses the split")
    folds = {"train": training, "calibration": calibration}
    counts = {fold: dict(sum((chapter_counts[c] for c in chapters), Counter())) for fold, chapters in folds.items()}
    check(all(counts[fold][k] > 0 for fold in folds for k in ("positive", "negative")), "A split lacks a class")
    return dict(seed=SEED, selection="sample chapter-component prefixes, minimize chapter then gap deviation from 20%; labels used only to report counts and verify both classes",
                duplicate_criterion="same normalized seven words, an eight-word stretch agreeing after deletion of up to one word per occurrence, or the same normalized Groth citation in unsegmented quotations",
                folds=folds, counts=counts, chapter_counts={c: chapter_counts[c] for c in sorted(chapter_counts)},
                repeated_components=sorted(groups), repeated_links=[{"chapters": pair, **links[pair]} for pair in sorted(links)])
