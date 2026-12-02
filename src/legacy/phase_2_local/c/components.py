"""Frozen encoder and parser adapters on the common Hartel word grid."""

from itertools import chain

import numpy as np

from bert_layer import LatinBertLayer, select_windows
from phase1_data import check, surface_words
from syntax_layer import StanzaLayer, gap_syntax, overlap_ids, punctuation


def words_for(sentence):
    text = sentence["text"]
    words = surface_words(text)
    if "words" in sentence:
        supplied = [
            {key: row[key] for key in ("word_id", "text", "start", "end")}
            for row in sentence["words"]
        ]
        check(supplied == words, f'Hartel word offsets changed for {sentence["sentence_id"]}')
    return words


def project_features(sentence, words, gaps, alignment):
    text = sentence["text"]
    identity = {key: sentence[key] for key in ("work_id", "chapter", "sentence_id") if key in sentence}
    windows = alignment["gap_window_ids"]
    check(len(gaps) == len(windows) == max(0, len(words) - 1), "Feature count changed")
    rows = []
    for left, right, syntax, (left_window, right_window) in zip(words, words[1:], gaps, windows):
        between = text[left["end"]:right["start"]]
        marks = punctuation(between)
        rows.append(dict(**identity, left_word_id=left["word_id"], right_word_id=right["word_id"],
                         left_span=[left["start"], left["end"]], right_span=[right["start"], right["end"]],
                         between=between, has_punctuation=any(marks.values()), **marks,
                         bert_left_missing=left_window is None, bert_right_missing=right_window is None,
                         **syntax))
    return rows


def original_syntax(sentence, words, analysis):
    check(analysis["text"] == sentence["text"] and analysis["words"] == words,
          f'Stanza archive text or grid changed for {sentence["sentence_id"]}')
    return gap_syntax(words, analysis["analysis"], analysis["units"])


class ItTbLayer(StanzaLayer):
    def __init__(self, folder):
        import stanza

        packages = {
            "tokenize": "ittb", "mwt": "ittb", "pos": "ittb_nocharlm",
            "lemma": "ittb_nocharlm", "depparse": "ittb_nocharlm",
        }
        self.pipeline = stanza.Pipeline(
            "la", dir=str(folder), package=None, processors=packages,
            download_method=None, tokenize_no_ssplit=True, use_gpu=False, verbose=False,
        )


class OffsetEncoder:
    """Frozen last layer, grouped on character offsets with the original window procedure."""

    def __init__(self, folder, expected_weight_hash=None):
        import torch
        from transformers import AutoConfig, AutoModel, AutoTokenizer
        from phase1_data import sha256

        if expected_weight_hash:
            path = folder / "model.safetensors"
            check(sha256(path) == expected_weight_hash, f"Checkpoint SHA-256 mismatch for {path}")
        self.torch = torch
        config = AutoConfig.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
        options = {"local_files_only": True, "trust_remote_code": False}
        self.tokenizer = AutoTokenizer.from_pretrained(folder, **options)
        check(self.tokenizer.is_fast, "A fast tokenizer is required for character offsets")
        if config.model_type in {"bert", "roberta"}:
            options["add_pooling_layer"] = False
        self.model = AutoModel.from_pretrained(folder, use_safetensors=True, **options).eval()
        self.model.requires_grad_(False)
        self.dimension = config.hidden_size
        self.special_count = self.tokenizer.num_special_tokens_to_add(pair=False)
        self.capacity = min(512, config.max_position_embeddings, self.tokenizer.model_max_length) - self.special_count
        probe = "Agricola uenit, et puer legit."
        ids = self.tokenizer(probe, add_special_tokens=False)["input_ids"]
        encoded = self.tokenizer(probe, return_special_tokens_mask=True)
        sequence = encoded["input_ids"]
        mask = encoded["special_tokens_mask"]
        kept = [index for index, bit in enumerate(mask) if not bit]
        stop = kept[-1] + 1
        check(sequence[kept[0]:stop] == ids and len(sequence) == len(ids) + self.special_count,
              "Expected one contiguous single-text token sequence")
        self.prefix, self.suffix = sequence[:kept[0]], sequence[stop:]

    def encode(self, text, words):
        tokens = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                                truncation=False, verbose=False)
        ids, offsets = tokens["input_ids"], tokens["offset_mapping"]
        pieces = [[] for _ in words]
        for token_id, (start, end) in enumerate(offsets):
            check(0 <= start <= end <= len(text), "Subword offset is outside the source text")
            for word_id in overlap_ids(words, start, end):
                pieces[word_id - 1].append(token_id)
        windows, gap_windows = select_windows(pieces, len(ids), self.capacity)
        hidden = {}
        for window in sorted(set(chain.from_iterable(gap_windows)) - {None}):
            start, end = windows[window]
            token_ids = self.prefix + ids[start:end] + self.suffix
            tensor = self.torch.tensor([token_ids], dtype=self.torch.long)
            with self.torch.inference_mode():
                final_layer = self.model(input_ids=tensor).last_hidden_state[0]
                hidden[window] = final_layer[len(self.prefix):len(self.prefix) + end - start].numpy()
        vectors = np.zeros((max(0, len(words) - 1), 2 * self.dimension), dtype=np.float32)
        for gap, pair in enumerate(gap_windows):
            for side, window in enumerate(pair):
                if window is None:
                    continue
                start, end = windows[window]
                selected = pieces[gap + side]
                check(start <= selected[0] <= selected[-1] < end, "Context window split a Hartel word")
                vectors[gap, side * self.dimension:(side + 1) * self.dimension] = hidden[window][
                    [index - start for index in selected]].mean(axis=0)
        check(np.isfinite(vectors).all(), "Nonfinite contextual vectors")
        alignment = dict(subword_ids=ids, subword_offsets=offsets, surface_word_to_subword_indices=pieces,
                         subword_windows=windows, gap_window_ids=gap_windows)
        return vectors, alignment


def new_encoder(arm, external):
    if arm == "philberta":
        from fetch_c import PHIL_SHA
        return OffsetEncoder(external / "philberta", expected_weight_hash=PHIL_SHA)
    if arm == "lamb":
        return OffsetEncoder(external / "lamb")
    return LatinBertLayer()


def coverage(identity, parse, alignment, gaps):
    words = parse["words"]
    hits = {word["word_id"]: [] for word in words}
    merged_parser = []
    for node in parse["analysis"]:
        if node["upos"] == "PUNCT":
            continue
        mapped = node["surface_word_ids"]
        for word_id in mapped:
            hits[word_id].append(node["analysis_id"])
        if len(mapped) > 1:
            merged_parser.append(dict(analysis_id=node["analysis_id"], word_ids=mapped))
    encoder_owners = {}
    for word_id, indices in enumerate(alignment["surface_word_to_subword_indices"], start=1):
        for subword in indices:
            encoder_owners.setdefault(subword, []).append(word_id)
    return dict(
        **identity,
        words=len(words),
        parser_warning=parse["warning"],
        parser_tokens=len(parse["analysis"]),
        parser_unmapped_words=[word for word, nodes in hits.items() if not nodes],
        parser_split_words=[word for word, nodes in hits.items() if len(nodes) > 1],
        parser_merged_tokens=merged_parser,
        encoder_subwords=len(alignment["subword_ids"]),
        encoder_windows=len(alignment["subword_windows"]),
        encoder_unmapped_words=[i for i, p in enumerate(alignment["surface_word_to_subword_indices"], 1) if not p],
        encoder_merged_tokens=[dict(subword=i, word_ids=owners) for i, owners in encoder_owners.items()
                               if len(owners) > 1],
        comparable_gaps=[g["left_word_id"] for g in gaps if not (
            g["syntax_left_missing"] or g["syntax_right_missing"] or
            g["bert_left_missing"] or g["bert_right_missing"])],
    )
