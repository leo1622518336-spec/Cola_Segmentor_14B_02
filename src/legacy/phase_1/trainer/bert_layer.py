"""Fixed Latin BERT with auditable Unicode subword-to-surface alignment."""

from bisect import bisect_right
import numpy as np

from phase1_data import BERT, check
from syntax_layer import overlap_ids


EMBEDDING = 768
BERT_COLUMNS = 2 * EMBEDDING


def select_windows(word_pieces, length, capacity):
    """Use overlapping whole-word windows, preferring balanced flanking context."""
    if length <= capacity:
        return [(0, length)], [(0 if left else None, 0 if right else None)
                              for left, right in zip(word_pieces, word_pieces[1:])]

    bounds = [(piece[0], piece[-1] + 1) if piece else None for piece in word_pieces]
    cuts = {0, length}
    forbidden = set()
    for bound in bounds:
        if bound:
            first, last = bound
            cuts.update((first, last))
            forbidden.update(range(first + 1, last))
    cuts = sorted(cuts - forbidden)
    windows = set()
    index = 0
    while index + 1 < len(cuts):
        first = cuts[index]
        last = cuts[bisect_right(cuts, first + capacity) - 1]
        if last > first:
            windows.add((first, last))
        index = max(index + 1, bisect_right(cuts, first + capacity // 2) - 1)

    def covering(first, last):
        return [(start, end) for start, end in windows if start <= first <= last <= end]

    def best(first, last, choices):
        return max(choices, key=lambda w: (min(first - w[0], w[1] - last),
                                           w[1] - w[0], -w[0]), default=None)

    # The regular overlap can miss an unusually large adjacent pair. Fill those gaps
    # from the same legal word cuts before selecting the best of the resulting windows.
    for left, right in zip(bounds, bounds[1:]):
        if left and right:
            first, last = min(left[0], right[0]), max(left[1], right[1])
            if not covering(first, last):
                extra = [(start, cuts[bisect_right(cuts, start + capacity) - 1])
                         for start in cuts if last - capacity <= start <= first]
                extra = [w for w in extra if w[1] >= last]
                if extra:
                    windows.add(best(first, last, extra))

    windows = sorted(windows)
    indices = {w: i for i, w in enumerate(windows)}

    def chosen_for(bound):
        return indices.get(best(*bound, covering(*bound))) if bound else None

    pairs = []
    for left, right in zip(bounds, bounds[1:]):
        shared = None
        if left and right:
            first, last = min(left[0], right[0]), max(left[1], right[1])
            shared = indices.get(best(first, last, covering(first, last)))
        pairs.append((shared, shared) if shared is not None else (chosen_for(left), chosen_for(right)))
    return windows, pairs


class LatinBertLayer:
    def __init__(self):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(BERT, local_files_only=True, trust_remote_code=False)
        self.model = AutoModel.from_pretrained(BERT, local_files_only=True, trust_remote_code=False,
                                               use_safetensors=True, add_pooling_layer=False).eval()
        self.model.requires_grad_(False)
        self.cls_id = self.tokenizer.cls_token_id
        self.sep_id = self.tokenizer.sep_token_id
        self.capacity = self.model.config.max_position_embeddings - 2
        check(self.tokenizer.is_fast and self.model.config.hidden_size == EMBEDDING and self.capacity == 510,
              "Unexpected Latin BERT architecture or tokenizer")
        probe = "Agricola uenit, et puer legit."
        check(self.tokenizer(probe)["input_ids"] ==
              [self.cls_id, *self.tokenizer(probe, add_special_tokens=False)["input_ids"], self.sep_id],
              "The pinned tokenizer uses different special tokens")

    def encode(self, text, words):
        encoded = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                                 truncation=False, verbose=False)
        ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
        word_pieces = [[] for _ in words]
        for index, (start, end) in enumerate(offsets):
            check(0 <= start <= end <= len(text), "Invalid Latin BERT offset")
            for word_id in overlap_ids(words, start, end):
                word_pieces[word_id - 1].append(index)

        windows, gap_windows = select_windows(word_pieces, len(ids), self.capacity)
        matrices = {}
        for window_id in sorted({window for pair in gap_windows for window in pair if window is not None}):
            first, last = windows[window_id]
            check(last - first <= self.capacity, "BERT window exceeds capacity")
            input_ids = self.torch.tensor([[self.cls_id, *ids[first:last], self.sep_id]], dtype=self.torch.long)
            with self.torch.inference_mode():
                matrices[window_id] = self.model(input_ids=input_ids).last_hidden_state[0, 1:-1].numpy()

        vectors = np.zeros((max(len(words) - 1, 0), BERT_COLUMNS), dtype=np.float32)
        for gap_index, pair in enumerate(gap_windows):
            for side, window_id in enumerate(pair):
                if window_id is not None:
                    first, last = windows[window_id]
                    pieces = word_pieces[gap_index + side]
                    check(first <= pieces[0] <= pieces[-1] < last, "Latin BERT window splits a surface word")
                    vectors[gap_index, side * EMBEDDING:(side + 1) * EMBEDDING] = matrices[window_id][
                        [piece - first for piece in pieces]].mean(axis=0)
        check(np.isfinite(vectors).all(), "Nonfinite Latin BERT contextual vectors")
        mapping = dict(subword_ids=ids, subword_offsets=offsets, surface_word_to_subword_indices=word_pieces,
                       subword_windows=windows, gap_window_ids=gap_windows)
        return vectors, mapping
