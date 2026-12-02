"""Surface-only span descriptions, exact-span posteriors and full-sentence decoding.

All arcs use zero-based half-open word intervals [start,end). A returned cut k
is after original word k (one-based) and before word k+1. Sentence margins are
always present. Gold labels, work names and sentence identifiers are not inputs.
"""
from __future__ import annotations

from functools import lru_cache
import re
import sys

from sources import ROOT
import numpy as np
from scipy.special import expit

sys.path.insert(1, str(ROOT / "src/legacy/workbench"))
from scripts.annotate_rhythm_pilot import analyze_word, unmark
from rhythm_groth import ACCENTS, QUANTITIES, WEAK, LEXICAL_QUE

FUNCTION_WORDS = frozenset(WEAK | {"non", "quod", "qui", "quae", "quos", "quo", "quia", "atque",
                                  "quoniam", "quomodo", "ubi", "tamen", "autem", "enim", "quoque",
                                  "uel", "seu", "dum", "neque", "quasi", "siue", "donec", "etsi"})
PAIRINGS = [{"non", "sed", "uerum"}, {"aut", "uel", "siue", "seu"}, {"nec", "neque"},
            {"ut", "sic", "sicut", "ita"}, {"tam", "quam"}, {"talis", "qualis"}, {"et", "atque", "ac"}]
PAIR_ID = {w: i + 1 for i, group in enumerate(PAIRINGS) for w in group}
VOWELS = "aeiouy"
DEFAULT_COSTS = (.27, .33, .39, .45, .51)
MIXES = (0., .5, 1.)
CHOICES = [(m, c) for m in MIXES for c in DEFAULT_COSTS]


@lru_cache(maxsize=50000)
def pronunciation(surface):
    # Hartel's <u> and <i> cover consonants as well as vowels. These rules
    # produce a proposed reading, and quantity uncertainty remains explicit.
    spelling = surface.casefold()
    spelling = re.sub(r"^u(?=[aeiou])|(?<=[aeiou])u(?=[aeio])", "v", spelling)
    spelling = re.sub(r"^i(?=[aeiou])|(?<=[aeou])i(?=[aeiou])", "j", spelling)
    report = analyze_word(spelling)
    n = max(1, len(report["nuclei"]))
    quantity = []
    for possibilities, basis in zip(report["syllable_quantity_within_word"], report["quantity_basis"]):
        if possibilities == ["-"]:
            quantity.append(1)
        elif basis == "unmarked_vowel_service_hypothesis":
            quantity.append(-1)
        else:
            quantity.append(-1 if len(possibilities) > 1 else 0)
    quantity = quantity or [-1]
    key = unmark(surface).translate(str.maketrans("jv", "iu"))
    first = n - 2 if n >= 2 else 0
    latest = first
    if n > 2:
        if quantity[-2] == 0:
            first = latest = n - 3
        elif quantity[-2] < 0:
            first = n - 3
    if key.endswith("que") and key not in LEXICAL_QUE and n > 1:
        first = latest = n - 2
    return key, n, first, latest, tuple(quantity)


def prefix(x):
    return np.r_[0, np.cumsum(x)]


def repeated(form):
    previous = {}
    dist = np.full(len(form), 99, dtype=np.int16)
    for i, value in enumerate(form):
        if value in previous:
            dist[i] = min(i - previous[value], 99)
        previous[value] = i
    return np.minimum(dist, 24)


@lru_cache(maxsize=200)
def layout(n):
    end = np.repeat(np.arange(1, n + 1, dtype=np.int32), np.arange(1, n + 1))
    offsets = np.r_[0, np.cumsum(np.arange(1, n + 1), dtype=np.int64)]
    start = np.arange(len(end), dtype=np.int32) - offsets[end - 1]
    return start.astype(np.int32), end, offsets


class Sentence:
    def __init__(self, text, word_offsets):
        surfaces = [text[a:b] for a, b in word_offsets]
        if not surfaces:
            raise ValueError("an original-word sentence requires at least one word")
        analyses = [pronunciation(w) for w in surfaces]
        words = [a[0] for a in analyses]
        self.n = len(words)
        self.start, self.end, self.offsets = layout(self.n)
        self.lengths = self.end - self.start
        self.syl = np.array([a[1] for a in analyses], dtype=np.int16)
        self.syl_start = prefix(self.syl)
        self.char_start = prefix([len(w) for w in words])
        self.stress_left = self.syl_start[:-1] + np.array([a[2] for a in analyses])
        self.stress_right = self.syl_start[:-1] + np.array([a[3] for a in analyses])
        self.weak = np.array([w in WEAK for w in words])
        self.collective = prefix(~self.weak)
        self.fun = np.r_[np.array([w in FUNCTION_WORDS for w in words]), False]
        self.par = np.r_[[PAIR_ID.get(w, 0) for w in words], 0]
        self.punct = np.array([True, *(any(c in ",;:.!?" for c in text[a:b])
                                     for (_, a), (b, _) in zip(word_offsets, word_offsets[1:])), True])
        self.punct_sum = prefix(self.punct)
        self.elision = prefix([bool(re.search(r"[aeiouy]m?$", x) and re.match(r"h?[aeiouy]", y))
                              for x, y in zip(words, words[1:])] + [False])
        self.ids = np.r_[[dict_id for dict_id in self._ids(words)], -1]
        self.stems = np.r_[self._ids([w[:4] for w in words]), -1]
        self.suffixes = np.r_[self._ids([w[-3:] for w in words]), -1]
        self.near_left = repeated(words)
        self.near_right = repeated(words[::-1])[::-1]
        self.outline = np.array([len(w) for w in words])
        self.prev_strong = np.maximum.accumulate(np.where(~self.weak, np.arange(self.n), -1))
        self.previous = np.r_[-1, self.prev_strong]
        # Long by position across an internal word junction, when the previous
        # word ends with a consonant and the next begins with a consonant.
        quantity = np.concatenate([np.array(a[4], dtype=np.int8) for a in analyses])
        for i in range(self.n - 1):
            if words[i] and words[i+1] and words[i][-1] not in VOWELS and words[i+1][0] not in VOWELS + "h":
                quantity[self.syl_start[i+1] - 1] = 1
        self.qmatch = []
        for _, pattern in QUANTITIES:
            size = len(pattern)
            ends = self.syl_start[1:]
            possible = np.array(ends >= size)
            mismatch = np.zeros(self.n, np.int16)
            known = np.zeros(self.n, np.int16)
            for j, value in enumerate(pattern[:-1]):
                q = quantity[np.maximum(0, ends - size + j)]
                mismatch += (q >= 0) & (q != int(value == "-"))
                known += (q >= 0)
            self.qmatch.append((size, possible & (mismatch == 0), known))

    @staticmethod
    def _ids(strings):
        mapping = {}
        return np.array([mapping.setdefault(s, len(mapping)) for s in strings], dtype=np.int32)

    def prosody_features(self, row):
        s, e = self.start[row], self.end[row]
        last = e - 1
        k = e - s
        syllables = self.syl_start[e] - self.syl_start[s]
        possible = np.zeros(len(e), dtype=np.int16)
        evidence = np.zeros(len(e), dtype=np.int16)
        for size, match, known in self.qmatch:
            can = (syllables >= size) & match[last]
            possible += can
            evidence = np.maximum(evidence, known[last] * can)
        # Two stresses must come from within the candidate. Negative indices
        # identify absent stresses and are masked before either pair can match.
        final_strong = self.previous[e]
        prior_strong = self.previous[np.maximum(final_strong, 0)]
        two = (prior_strong >= s) & (final_strong >= s)
        prev = np.maximum(0, prior_strong)
        final = np.maximum(0, final_strong)
        accents = []
        for early in (self.stress_left, self.stress_right):
            for late in (self.stress_left, self.stress_right):
                between = late[final] - early[prev] - 1
                tail = self.syl_start[e] - late[final] - 1
                ok = np.zeros(len(e), dtype=bool)
                for a, b in ACCENTS:
                    ok |= (between == a) & (tail == b)
                accents.append(ok & two)
        return [k, syllables, self.elision[last] - self.elision[s], self.char_start[e] - self.char_start[s],
                self.collective[e] - self.collective[s], self.syl[s], self.syl[last],
                self.syl_start[e] - self.stress_left[last], self.syl_start[e] - self.stress_right[last],
                possible, evidence, np.sum(accents, axis=0), self.weak[s], self.weak[last],
                self.fun[s], self.fun[e], self.punct[s], self.punct[e],
                self.punct_sum[e] - self.punct_sum[s + 1], s == 0, e == self.n,
                ((self.ids[s] == self.ids[e]) & (e < self.n)),
                ((self.stems[s] == self.stems[e]) & (e < self.n)),
                ((self.suffixes[last] == self.suffixes[(s-1) % (self.n+1)]) & (s > 0)),
                ((self.par[s] == self.par[e]) & (self.par[s] > 0)),
                self.near_left[s], self.near_right[s], self.near_left[last], self.near_right[last],
                self.outline[s], self.outline[last]]

    def evidence(self, logits):
        z = np.asarray(logits, dtype=np.float64)
        if z.shape != (self.n-1,) or not np.isfinite(z).all():
            raise ValueError("one finite logit is required per internal Hartel word gap")
        s, e = self.start, self.end
        marg = np.r_[12., z, 12.]
        # log P(span) for independent internal cuts, including both margins
        # with probability one and no non-gold extra cut inside the span.
        interior = prefix(np.logaddexp(0., marg))
        log_no = interior[e] - interior[s+1]
        log_cut = -np.logaddexp(0., -marg)
        log_cut[[0, self.n]] = 0.
        prior = np.exp(log_cut[s] + log_cut[e] - log_no)
        eligible = (self.lengths <= 24) & (prior > .0003)
        row = np.flatnonzero(eligible)
        a, b = s[row], e[row]
        # Interior max from a bounded table; empty interiors have a fixed
        # sentinel. Full-coverage fallback for other arcs is the independent
        # posterior, so arbitrary-length inputs can still yield long cola.
        strength = np.full((self.n+1, 25), -12., dtype=np.float32)
        for length in range(2, min(self.n, 24)+1):
            strength[length:, length] = np.maximum(strength[length-1:-1, length-1], marg[length-1:-1])
        feats = [np.log(np.maximum(prior[row], 1e-14)), log_no[row], strength[b, b-a],
                 marg[a], marg[b], np.minimum(marg[a], marg[b]), np.maximum(marg[a], marg[b]),
                 marg[np.maximum(0, a-1)], marg[np.minimum(self.n, b+1)],
                 np.where(b-a>1, marg[a+1], -12.), np.where(b-a>1, marg[b-1], -12.)]
        return prior, row, np.column_stack(feats + self.prosody_features(row)).astype(np.float32)

    def supervised(self, gap_labels):
        y = np.array([1, *(-1 if v is None else v for v in gap_labels), 1], dtype=np.int8)
        n_unknown = prefix(y == -1)
        n_cuts = prefix(y == 1)
        a, b = self.start, self.end
        known = n_unknown[b+1] == n_unknown[a]
        positive = (y[a] == 1) & (y[b] == 1) & (n_cuts[b] == n_cuts[a+1])
        return known, positive

    def reward(self, base, fitted, choices):
        mixtures = np.array([c[0] for c in choices])
        costs = np.array([c[1] for c in choices])
        return base[:, None] + (fitted - base)[:, None] * mixtures - costs

    def decode(self, rewards):
        if rewards.ndim == 1:
            rewards = rewards[:, None]
        n, columns = self.n, rewards.shape[1]
        best = np.full((n+1, columns), -np.inf)
        best[0] = 0.
        back = np.zeros((n+1, columns), dtype=np.int32)
        ids = np.arange(columns)
        for end in range(1, n+1):
            block = rewards[self.offsets[end-1]:self.offsets[end]]
            current = best[:end] + block
            prev = current.argmax(axis=0)
            back[end] = prev
            best[end] = current[prev, ids]
        outputs = []
        for k in range(columns):
            stops = []
            cursor = int(back[n, k])
            while cursor:
                stops.append(cursor)
                cursor = int(back[cursor, k])
            outputs.append(stops[::-1])
        return outputs


def span_probabilities(sent, logits, learner):
    independent, indices, x = sent.evidence(logits)
    posterior = independent.copy()
    if len(x):
        posterior[indices] = learner.predict_proba(x)[:, 1]
    return independent, posterior


def decode(text, word_offsets, gap_logits, learner, mixture, cost):
    """Public inference entry point. Scores may come from a different gap model."""
    s = Sentence(text, word_offsets)
    base, fitted = span_probabilities(s, gap_logits, learner)
    return s.decode(s.reward(base, fitted, [(mixture, cost)]))[0]
