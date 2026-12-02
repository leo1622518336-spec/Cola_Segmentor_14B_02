"""Groth pp. 8–12: separate quantity, accent and word-boundary analysis.

Preferred readings are selected BEFORE classification, never against the corpus.
Unknown lengths stay unknown in the source; the provisional short reading below
is recorded as an assumption, not a lexical fact. See docs/rhythm-refinement-2026-11-12.md.
"""
from itertools import product
import re

VERSION = 'groth-inference-v1'
ACCENTS = {(2, 1): 'P', (2, 2): 'T', (4, 1): 'V', (3, 1): 'TT'}
BASES = {'1': '-u--x', '2': '-u--ux', '3': '-u--u-x', '4': '-u--u-u-x'}
QUANTITIES = [(name, pattern) for name, pattern in BASES.items()]
# A superscript counts long positions, not syllable offsets (Groth p.12).
for name, pattern in BASES.items():
    for ordinal, index in enumerate(i for i, q in enumerate(pattern) if q == '-'):
        QUANTITIES.append((name + str(ordinal + 1).translate(str.maketrans('12345', '¹²³⁴⁵')),
                           pattern[:index] + 'uu' + pattern[index + 1:]))
QUANTITIES.append(('Ditr.', '-u-x'))
GREEK = 'αβγδεζηθικλμνξοπρστυφχψω'
WEAK = {'et', 'in', 'ad', 'a', 'ab', 'de', 'ex', 'e', 'per', 'pro', 'cum', 'ut',
        'nec', 'ne', 'si', 'sed', 'aut', 'uel', 'ac', 'at', 'an', 'nam', 'est', 'esse'}
LEXICAL_QUE = {'atque', 'neque', 'itaque', 'quoque', 'ubique', 'undique', 'utique', 'quisque', 'quaeque', 'quodque'}
OTHER = {'quantity': '其他数量', 'accent': '其他重音', 'joint': '非联合型', 'full': '非典型'}


def word_stresses(word):
    from rhythm_reading_engine import lexical_key
    key = lexical_key(word['surface'])
    n = len(word['syllables_candidate'])
    if not n:
        return [None]
    stress = list(word['stress_syllable_indices_zero_based']) or [max(0, n - 3)]
    if word.get('preferred_quantity_overrides', {}).get(n - 2) == '-' and n > 2:
        stress = [n - 2] + stress
    if key.endswith('que') and key not in LEXICAL_QUE and n > 1:
        stress = [n - 2] + stress
    if key in WEAK:
        stress = [None] + stress  # attached reading first, stressed reading retained
    return list(dict.fromkeys(stress))


def classify_reading(flat, stresses, quantities):
    """Classify a fixed reading; no attempt to improve its reference match."""
    n = len(flat)
    positions = [i for i, s in enumerate(flat) if stresses[s['word_index']] == s['source_syllable_index']]
    pair = (positions[-1] - positions[-2] - 1, n - positions[-1] - 1) if len(positions) >= 2 else None
    accent = ACCENTS.get(pair)
    qmatches = [(q, pat) for q, pat in QUANTITIES if n >= len(pat) and
                ''.join(quantities[-len(pat):-1]) == pat[:-1]]
    # Prefer the longest compatible clausula; stable inventory order breaks ties.
    qmatches.sort(key=lambda row: -len(row[1]))
    quantity, pattern = qmatches[0] if qmatches else (None, '')
    accent_length = sum(pair) + 2 if accent else 0
    # Joint labels require the quantity and accent to describe the SAME suffix.
    joint = accent + quantity if accent and quantity and accent_length == len(pattern) and quantity != 'Ditr.' else None
    if joint:
        base, length = joint, len(pattern)
    elif accent:
        base, length = accent, accent_length
    elif quantity:
        base, length = quantity, len(pattern)
    else:
        base, length = OTHER['full'], min(8, n)
    start = n - length
    boundaries = [i - start for i in range(start + 1, n) if flat[i - 1]['word_index'] != flat[i]['word_index']]
    suffix = ''.join(GREEK[i] for i in boundaries if i < len(GREEK))
    full = base + suffix if base not in ('Ditr.', OTHER['full']) else base
    return {'full': full, 'joint': joint or OTHER['joint'], 'quantity': quantity or OTHER['quantity'],
            'accent': accent or OTHER['accent'], 'accent_pattern': list(pair) if pair else None,
            'quantity_pattern': ''.join(quantities[:-1]) + ('x' if n else ''),
            'word_boundaries': boundaries, 'suffix_start': start, 'stress_positions': positions,
            'quantity_alternatives': [q for q, _ in qmatches[1:]]}


def infer(unit):
    from rhythm_reading_engine import lexical_key
    words = unit['words'][-4:]
    candidates = unit.get('candidates', [])
    readings = []
    reasons = set()
    if unit.get('truncated'):
        reasons.add('候选路径达到枚举上限')
    # Hiatus before elision in conservative mode; original candidate order is
    # otherwise stable. No rhythm label or reference enters this ordering.
    ordered = sorted(candidates, key=lambda c: sum(op['kind'] in ('elision', 'prodelision_est') for op in c.get('operations', [])))
    for ci, candidate in enumerate(ordered):
        flat = candidate.get('syllables') or []
        if not flat:
            continue
        stresses = [word_stresses(w) for w in words]
        q = [s['quantity'] if s['quantity'] != '?' else
             words[s['word_index']].get('preferred_quantity_overrides', {}).get(s['source_syllable_index'], 'u') for s in flat]
        # Variation only in the clausula window; unknown source values remain ?.
        qoptions = [(q[i], '-' if q[i] == 'u' else 'u') if s['quantity'] == '?' and i >= len(flat) - 10 and i < len(flat) - 1 else (q[i],)
                    for i, s in enumerate(flat)]
        for stress in product(*stresses):
            readings.append(classify_reading(flat, stress, q))
            if len(readings) >= 128:
                break
        # Include quantitative alternatives for the preferred accent reading.
        first_stress = tuple(s[0] for s in stresses)
        for qs in product(*qoptions):
            if list(qs) != q:
                readings.append(classify_reading(flat, first_stress, qs))
            if len(readings) >= 256:
                reasons.add('候选路径达到枚举上限')
                break
        if len(readings) >= 256:
            break
    if not readings:
        readings = [dict(OTHER, accent_pattern=None, quantity_pattern='', word_boundaries=[], stress_positions=[])]
        reasons.add('片段过短或没有可扫描音节')
    preferred = readings[0]
    # Only final four words affect this bounded scan; disclose all assumptions.
    if any('?' in q for w in words for q in w['syllable_quantity_within_word']):
        reasons.add('缺少词汇音长；先用形态候选，其余暂读短音，长音备选另列')
    if any(any('proposal_requires_review' in f for f in w.get('flags', [])) for w in words):
        reasons.add('词形或辅音 i 的规则推断需要语境复核')
    if any(w.get('reading_source') == 'cached_lexical_hypothesis' for w in words):
        reasons.add('词汇缓存尚未经当前语境消歧')
    if any(len(word_stresses(w)) > 1 for w in words):
        reasons.add('重音、弱词或附着词存在备选读法')
    if any(lexical_key(w['surface']) == 'itaque' or any('requires_lexical_review' in f or 'consonantal_u' in f for f in w.get('flags', [])) for w in words):
        reasons.add('词法或元音分合需要核对')
    if len({r['full'] for r in readings}) > 1:
        reasons.add('省音、音长或重音备选产生不同标签')
    if preferred['full'] == OTHER['full']:
        reasons.add('首选读法未落入已实现的 Groth 型式')
    result = {}
    for d in ('full', 'joint', 'quantity', 'accent'):
        options = list(dict.fromkeys(r[d] for r in readings))
        doubtful = bool(reasons) or preferred[d] == OTHER[d]
        result[d] = {'value': preferred[d], 'options': options,
                     'status': 'tentative' if doubtful else 'resolved', 'uncertain': doubtful,
                     'reason': 'provisional_reading' if doubtful else None, 'reasons': sorted(reasons)}
    unit['inference'] = {'version': VERSION, 'preferred': preferred, 'reasons': sorted(reasons),
                         'reading_count': len(readings), 'selection_policy': 'linguistic_reading_before_classification',
                         'sources': ['Groth 2021 pp.8–12', 'Allen and Greenough §12', 'Holmes 2017 pp.251–259']}
    return result
