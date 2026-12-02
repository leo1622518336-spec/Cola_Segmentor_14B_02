"""Surface words, intervening punctuation and lossless character slices."""
import re
import unicodedata

WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
STOP = re.compile(r"""[.!?]+(?:[»”’"')\]]*)(?=\s|$)""")
ORDINAL = re.compile(r"\b[IVXLCDM]{1,8}$")


def norm(w):
    return unicodedata.normalize("NFKC", w).casefold().translate(str.maketrans("vj", "ui"))


def punct(c):
    return c in "<>" or unicodedata.category(c).startswith("P")


def tokens(text, words, mask=False):
    sequence, positions = [], []
    prev = 0
    for i, (a, b) in enumerate(words):
        # Only punctuation between two original words is ablated; fixed sentence margins remain.
        if not (mask and i):
            sequence.extend(c for c in text[prev:a] if punct(c))
        positions.append(len(sequence))
        sequence.append(text[a:b])
        prev = b
    sequence.extend(c for c in text[prev:] if punct(c))
    return sequence, positions


def chunks(text, offsets):
    bounds = [0, *offsets, len(text)]
    return [text[a:b] for a,b in zip(bounds,bounds[1:])]


def sentence_axes(text, roman_ordinals=False):
    """Use Hartel paragraph/terminal conventions, optionally protecting numbered headings."""
    out = []
    for line in re.finditer(r"[^\r\n]+", text):
        s = line.start()
        for stop in [*STOP.finditer(line[0]), None]:
            if stop and roman_ordinals and stop[0].startswith(".") and ORDINAL.search(line[0][:stop.start()]):
                continue
            e = line.start()+stop.end() if stop else line.end()
            a = s
            while a < e and text[a].isspace():
                a += 1
            words = [m.span() for m in WORD.finditer(text[a:e])]
            if words:
                out.append((a,e,words))
            elif text[a:e].strip() and out:
                previous,_,axis=out[-1]
                out[-1]=(previous,e,axis)
            s = e
    return out

