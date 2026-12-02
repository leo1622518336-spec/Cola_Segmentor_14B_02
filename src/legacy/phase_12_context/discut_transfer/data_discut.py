"""Raw words and punctuation, fixed multilingual prompts, and first-subword supervision."""
from collections import Counter
from functools import lru_cache
import re
from paths_discut import CACHE, HISTORY, MODEL, SOURCE, protocol, read, rows, save, sha, source_lock
import numpy as np


@lru_cache(maxsize=1)
def tokenizer():
    from transformers import XLMRobertaTokenizerFast
    source_lock()
    return XLMRobertaTokenizerFast.from_pretrained(SOURCE, local_files_only=True)


def record(text, words, tok=None):
    tok = tokenizer() if tok is None else tok
    cfg = protocol()
    units = [f"[LANG={cfg['language']}]", f"[FRAME={cfg['framework']}]"]
    mapping = []
    cursor = 0
    for start, end in words:
        assert cursor <= start < end <= len(text)
        units.extend(re.findall(r'\w+|[^\w\s]', text[cursor:start]))
        mapping.append(len(units))
        units.append(text[start:end])
        cursor = end
    units.extend(re.findall(r'\w+|[^\w\s]', text[cursor:]))
    encoded = tok(units, is_split_into_words=True, add_special_tokens=False)
    ids, owners = encoded['input_ids'], encoded.word_ids()
    assert len(ids) == len(owners) and all(w is not None for w in owners)
    prefix_end = next(i for i, w in enumerate(owners) if w >= 2)
    tags, body = ids[:prefix_end], ids[prefix_end:]
    owners = owners[prefix_end:]
    first = {}
    for i, word in enumerate(owners):
        first.setdefault(word, i)
    capacity = cfg['max_tokens'] - 2 - len(tags)
    step = capacity - cfg['overlap_tokens']
    assert step > 0 and all(u in first for u in mapping)
    beginnings = [0]
    while beginnings[-1] + capacity < len(body):
        nxt = min(beginnings[-1] + step, max(0, len(body) - capacity))
        assert nxt > beginnings[-1]
        beginnings.append(nxt)
    windows = [[tok.bos_token_id, *tags, *body[a:a + capacity], tok.eos_token_id] for a in beginnings]
    selected = []
    for unit in mapping:
        position = first[unit]
        available = [i for i, a in enumerate(beginnings) if a <= position < min(a + capacity, len(body))]
        best = max(available, key=lambda i: min(position - beginnings[i],
                   min(beginnings[i] + capacity, len(body)) - position - 1))
        selected.append([best, position - beginnings[best] + len(tags) + 1])
    assert all(windows[w][at] == body[first[unit]] for unit, (w, at) in zip(mapping, selected))
    return dict(ids=windows, mapping=selected)


def prepare():
    target = MODEL / 'tokenization.json'
    signature = dict(axis_sha256=sha(HISTORY / 'hartel.jsonl'), protocol_sha256=sha(__import__('pathlib').Path(__file__).with_name('protocol.json')),
                     source_sha256=sha(SOURCE / 'source.json'), tokenizer_sha256=sha(SOURCE / 'tokenizer.json'),
                     implementation_sha256=sha(__import__('pathlib').Path(__file__)))
    if target.exists():
        value = read(target)
        assert value['signature'] == signature
        return value
    axis = rows(HISTORY / 'hartel.jsonl')
    tok = tokenizer()
    records, windows = [], []
    for i, sentence in enumerate(axis):
        rec = record(sentence['text'], sentence['words'], tok)
        rec['window_start'] = len(windows)
        windows.extend(dict(sentence=i, local=j, ids=ids) for j, ids in enumerate(rec['ids']))
        records.append(rec)
    value = dict(signature=signature, records=records, windows=windows, sentences=len(axis),
                 words=sum(len(r['mapping']) for r in records), windows_count=len(windows))
    save(target, value)
    print('tokenized DiscUT', len(axis), 'sentences', len(windows), 'windows', flush=True)
    return value


def batches(windows, ids, rng=None):
    cfg = protocol()
    sizes = np.array([len(windows[i]['ids']) for i in ids], float)
    if rng is not None:
        sizes += rng.uniform(-3, 3, len(ids))
    order = [int(ids[j]) for j in np.argsort(sizes, kind='stable')]
    out, current, width = [], [], 0
    for i in order:
        size = len(windows[i]['ids'])
        if current and ((len(current) + 1) * max(width, size) > cfg['token_budget'] or len(current) >= cfg['max_batch']):
            out.append(current)
            current, width = [], 0
        current.append(i)
        width = max(width, size)
    if current:
        out.append(current)
    if rng is not None:
        rng.shuffle(out)
    return out


class Corpus:
    def __init__(self):
        value = prepare()
        self.records, self.windows = value['records'], value['windows']
        self.axis, self.answers = rows(HISTORY / 'hartel.jsonl'), rows(HISTORY / 'answers.jsonl')
        self.labels = [np.full(len(w['ids']), -100, np.int64) for w in self.windows]
        self.known = Counter()
        for sid, (sentence, answer, rec) in enumerate(zip(self.axis, self.answers, self.records)):
            assert sentence['sid'] == answer['sid'] and len(answer['y']) + 1 == len(rec['mapping'])
            if answer['reuse']:
                continue
            for j, target in enumerate(answer['y'], 1):
                if target is None:
                    continue
                win, at = rec['mapping'][j]
                idx = rec['window_start'] + win
                assert self.labels[idx][at] == -100
                self.labels[idx][at] = int(target)
                self.known[sid] += 1
        self.cache_meta = read(CACHE / 'cache.json') if (CACHE / 'cache.json').exists() else None

    def training(self, key, balanced):
        groups = list(map(int, key))
        selected = [i for i, w in enumerate(self.windows) if self.axis[w['sentence']]['fold'] in groups and
                    (self.labels[i] >= 0).any()]
        counts = Counter()
        positive = negative = 0
        for i in selected:
            sid = self.windows[i]['sentence']
            counts[self.axis[sid]['work']] += int((self.labels[i] >= 0).sum())
            positive += int((self.labels[i] == 1).sum())
            negative += int((self.labels[i] == 0).sum())
        median = np.median(list(counts.values()))
        weights = {w: float(np.clip(np.sqrt(median / n), .30, 2.8)) if balanced else 1. for w, n in counts.items()}
        pos = float(np.clip(np.sqrt(negative / max(positive, 1)), 1., 3.)) if balanced else 1.
        assert positive + negative == sum(self.known[sid] for sid in self.known if self.axis[sid]['fold'] in groups)
        return selected, weights, pos, dict(groups=groups, works=sorted(counts), observed_gaps=positive + negative,
              positive=positive, negative=negative, windows=len(selected), balanced=balanced,
              work_weights=weights, positive_class_weight=pos)

    @lru_cache(maxsize=6)
    def chunk(self, chunk):
        return np.load(CACHE / f'chunk_{chunk:04}.npy', mmap_mode='r', allow_pickle=False)

    def hidden(self, i):
        assert self.cache_meta is not None
        chunk, lo, hi = self.cache_meta['lookup'][i]
        return self.chunk(chunk)[lo:hi]

    def bundle(self, ids, work_weights=None):
        import torch
        width = max(len(self.windows[i]['ids']) for i in ids)
        h = np.zeros((len(ids), width, 1024), np.float32)
        m = np.zeros((len(ids), width), bool)
        y = np.full((len(ids), width), -100, np.int64)
        w = np.ones((len(ids), 1), np.float32)
        for j, i in enumerate(ids):
            n = len(self.windows[i]['ids'])
            h[j, :n], m[j, :n], y[j, :n] = self.hidden(i), True, self.labels[i]
            if work_weights is not None:
                w[j, 0] = work_weights[self.axis[self.windows[i]['sentence']]['work']]
        return tuple(torch.from_numpy(a) for a in (h, m, y, w))

