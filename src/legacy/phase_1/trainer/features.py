"""Shared raw-sentence feature extraction used in fitting and in the deployed divider."""

from collections import Counter
import gc

import numpy as np

from bert_layer import BERT_COLUMNS, LatinBertLayer
from phase1_data import check, surface_words, write_rows, write_text
from syntax_layer import PUNCT_FEATURES, StanzaLayer, punctuation


TEXT_FLAGS = (*PUNCT_FEATURES, "bert_left_missing", "bert_right_missing")


def torch_cpu():
    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)


def raw_features(texts, *, progress=False):
    """Use the same per-sentence passes for training, public prediction, and offline replay."""
    word_index = [surface_words(text) for text in texts]
    check(all(word_index), "Each submitted sentence must contain a lexical word")
    syntax = StanzaLayer()
    parses = []
    for index, (text, words) in enumerate(zip(texts, word_index), 1):
        parses.append(syntax.analyze(text, words))
        if progress and (index % 50 == 0 or index == len(texts)):
            print(f"Stanza raw sentences: {index}/{len(texts)}", flush=True)
    del syntax
    gc.collect()

    bert = LatinBertLayer()
    packets = []
    for index, parse in enumerate(parses, 1):
        text, words = parse["text"], parse["words"]
        vectors, alignment = bert.encode(text, words)
        features = []
        for left, right, units, (left_window, right_window) in zip(
                words, words[1:], parse["gaps"], alignment["gap_window_ids"]):
            intervening = text[left["end"]:right["start"]]
            marks = punctuation(intervening)
            features.append(dict(left_word_id=left["word_id"], right_word_id=right["word_id"],
                                 left_span=[left["start"], left["end"]], right_span=[right["start"], right["end"]],
                                 between=intervening, has_punctuation=any(marks.values()), **marks,
                                 bert_left_missing=left_window is None, bert_right_missing=right_window is None,
                                 **units))
        count = len(words) - 1
        check(len(features) == count == len(parse["gaps"]) == vectors.shape[0] == len(alignment["gap_window_ids"]),
              "Internal gap coverage error")
        packets.append(dict(parse=parse, features=features, embeddings=vectors, alignment=alignment))
        if progress and (index % 50 == 0 or index == len(texts)):
            print(f"Latin BERT raw sentences: {index}/{len(texts)}", flush=True)
    del bert
    gc.collect()
    return packets


def feature_outputs(packets, metadata, folder, *, save_vectors):
    check(len(packets) == len(metadata), "Sentence metadata count mismatch")
    coverage = Counter()
    examples = {"parse_warning_sentences": [], "bert_windowed_sentences": [], "bert_missing_word_ids": [],
                "stanza_unmapped_word_ids": []}
    syntax_rows, conllu, encoding_rows, gap_features, vectors = [], [], [], [], []
    for packet, identity in zip(packets, metadata):
        parse = packet["parse"]
        text, words, nodes, units = (parse[k] for k in ("text", "words", "analysis", "units"))
        sid = identity["sentence_id"]
        syntax_rows.append(dict(**identity, text=text, words=words, analysis=nodes, units=units, warning=parse["warning"]))
        comments = f"# sent_id = {sid}\n# text = {text}"
        status = f"\n# parse_warning = {parse['warning']}" if parse["warning"] else ""
        conllu.append(f"{comments}{status}\n{parse['conllu']}".rstrip() + "\n\n")
        encoding_rows.append(dict(**identity, **packet["alignment"]))
        coverage.update(sentences=1, surface_words=len(words), analysis_words=len(nodes), units=len(units),
                        discontinuous_units=sum(u["discontinuous"] for u in units), positions=len(packet["features"]),
                        sentences_with_analysis_warning=bool(parse["warning"]),
                        sentences_without_analysis=not nodes,
                        bert_windowed_sentences=len(packet["alignment"]["subword_windows"]) > 1)
        coverage["max_bert_subwords"] = max(coverage["max_bert_subwords"], len(packet["alignment"]["subword_ids"]))
        if parse["warning"]:
            examples["parse_warning_sentences"].append(dict(sentence_id=sid, warning=parse["warning"]))
        if len(packet["alignment"]["subword_windows"]) > 1:
            examples["bert_windowed_sentences"].append(sid)
        stanza_ids = {w for a in nodes if a["upos"] != "PUNCT" for w in a["surface_word_ids"]}
        stanza_missing = sorted(set(range(1, len(words) + 1)) - stanza_ids)
        bert_missing = [word_id for word_id, pieces in enumerate(packet["alignment"]["surface_word_to_subword_indices"], 1)
                        if not pieces]
        if stanza_missing:
            examples["stanza_unmapped_word_ids"].append(dict(sentence_id=sid, word_ids=stanza_missing))
        if bert_missing:
            examples["bert_missing_word_ids"].append(dict(sentence_id=sid, word_ids=bert_missing))
        coverage.update(stanza_unmapped_words=len(stanza_missing), bert_unmapped_words=len(bert_missing),
                        analysis_words_projecting_multiple_words=sum(len(a["surface_word_ids"]) > 1 for a in nodes))
        for row in packet["features"]:
            index = len(gap_features)
            gap_features.append(dict(**identity, embedding_row=index, **row))
            coverage.update(bert_missing_sides=row["bert_left_missing"] + row["bert_right_missing"],
                            syntax_missing_sides=row["syntax_left_missing"] + row["syntax_right_missing"])
        if save_vectors:
            vectors.append(packet["embeddings"])

    outputs = [folder / name for name in ("syntax.jsonl", "dependencies.conllu", "subword_alignment.jsonl", "features.jsonl")]
    write_rows(outputs[0], syntax_rows)
    write_text(outputs[1], "".join(conllu))
    write_rows(outputs[2], encoding_rows)
    write_rows(outputs[3], gap_features)
    if save_vectors:
        output = folder / "bert_gap_vectors.npy"
        tmp = output.with_name(output.name + ".tmp")
        with tmp.open("wb") as stream:
            np.save(stream, np.concatenate(vectors, axis=0), allow_pickle=False)
        tmp.replace(output)
        outputs.append(output)
    return outputs, gap_features, dict(coverage=coverage, examples=examples, bert_dimensions=BERT_COLUMNS)
