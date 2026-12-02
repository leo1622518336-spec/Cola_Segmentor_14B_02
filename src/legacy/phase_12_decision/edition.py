"""Transfer punctuation from an independent edition by matching ordinary Latin word sequences."""
import argparse
from collections import defaultdict
from functools import lru_cache
from html.parser import HTMLParser
from pathlib import Path
import re
import unicodedata
import urllib.parse
import urllib.request

from common import DATA, ROOT, save, sha, surfaces

EXTERNAL = ROOT / "assets/phase_12_decision/migne"
SITE = "https://la.wikisource.org/wiki/"
COLLECTIONS = ("Epistolae_1_(Cyprianus_Carthaginensis)", "Epistolae_2_(Cyprianus_Carthaginensis)",
               "Epistola_(Cyprianus_Carthaginensis)")
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
COL = re.compile(r"\(?\b0\d{3}[A-D]\b\)?")
MARK = re.compile(r"[,;:.!?]")
TRANS = str.maketrans({"v":"u","j":"i","æ":"ae","œ":"oe"})


class EditionHTML(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.active = False
        self.parts = []
        self.links = {}
        self.revision = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "div" and "mw-parser-output" in attrs.get("class","").split():
            self.active = True
        if tag == "div" and attrs.get("id") == "catlinks":
            self.active = False
        if tag == "a" and self.active and attrs.get("href","").startswith("/wiki/"):
            self.links[attrs.get("title","")] = attrs["href"]
        if tag == "a" and "oldid=" in attrs.get("href","") and "title=" in attrs["href"]:
            rev = re.search(r"[?&]oldid=(\d+)", attrs["href"])
            if rev:
                self.revision = rev[1]
        if tag in ("p","div","li","br","h2","h3","dt","dd") and self.active:
            self.parts.append(" ")

    def handle_data(self, text):
        if self.active:
            self.parts.append(text)


def fetch(title):
    name = urllib.parse.unquote(title.replace("/wiki/",""))
    path = EXTERNAL / (name.replace("/", "_") + ".html")
    path.parent.mkdir(parents=True, exist_ok=True)
    url = SITE + urllib.parse.quote(name, safe="()_/,")
    if not path.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "LatinColometryResearch/1.0 (scholarly text alignment)"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            blob = resp.read()
        if len(blob) < 3000:
            raise ValueError(f"Incomplete edition response for {name}")
        path.write_bytes(blob)
    doc = EditionHTML()
    doc.feed(path.read_text(encoding="utf-8"))
    return doc, dict(title=name, url=url, revision=doc.revision, sha256=sha(path), file=path.name)


def download():
    index, _ = fetch("Patrologia_Latina/4")
    names = list(COLLECTIONS)
    starts = ("De habitu virginum","De lapsis","De unitate ecclesiae","De oratione dominica","Ad Demetrianum",
              "De mortalitate","De opere et eleemosynis","De bono patientiae","De zelo et livore",
              "Epistola de exhortatione martyrii","Testimonia adversus Judaeos")
    for start in starts:
        match = [page for key,page in index.links.items() if key.casefold().startswith(start.casefold())]
        if match:
            names.append(match[0])
    documents, sources = [], []
    for name in dict.fromkeys(names):
        try:
            doc, meta = fetch(name)
        except (OSError, ValueError) as e:
            print(name, type(e).__name__, e, flush=True)
            continue
        # Column markers are editorial coordinates, never evidence of a cut.
        body = COL.sub(" ", "".join(doc.parts))
        documents.append(body)
        sources.append(meta)
        print(name, len(body), flush=True)
    save(EXTERNAL / "manifest.json", dict(edition="Migne, Patrologia Latina, 1844",
         transcriptions="Latin Wikisource / Corpus Corporum", sources=sources))
    return documents


@lru_cache(100000)
def norm(w):
    return "".join(c for c in unicodedata.normalize("NFD", w.casefold().translate(TRANS))
                   if unicodedata.category(c) != "Mn")


class PunctuationLookup:
    def __init__(self, documents):
        self.tokens = []
        self.marks = []
        self.bigrams = defaultdict(list)
        for doc_num, body in enumerate(documents):
            positions = list(WORD.finditer(body))
            words = [norm(w[0]) for w in positions]
            marks = [MARK.search(body[a.end():b.start()]) for a, b in zip(positions,positions[1:])]
            self.tokens.append(words)
            self.marks.append([m[0] if m else "" for m in marks])
            for j in range(len(words)-1):
                self.bigrams[(words[j],words[j+1])].append((doc_num,j))

    def match(self, words, gap):
        # Require at least five identical surrounding words, wherever they occur
        # in the alternate edition. Ties with differing punctuation abstain.
        candidates = self.bigrams.get(tuple(words[gap:gap+2]), ())
        best, marks = 4, set()
        for doc_num, j in candidates:
            tokens = self.tokens[doc_num]
            lo = 0
            while lo < 10 and gap-lo>0 and j-lo>0 and words[gap-lo-1] == tokens[j-lo-1]:
                lo += 1
            hi = 0
            while (hi < 10 and gap+hi+2 < len(words) and j+hi+2 < len(tokens)
                   and words[gap+hi+2] == tokens[j+hi+2]):
                hi += 1
            score = lo + 2 + hi
            if score < 5 or score < best:
                continue
            mark = self.marks[doc_num][j]
            if score > best:
                best, marks = score, {mark}
            else:
                marks.add(mark)
        return marks.pop() if len(marks)==1 else None


def main():
    import numpy as np
    docs = download()
    lookup = PunctuationLookup(docs)
    public = surfaces(auxiliary=True)
    codes = []
    for s in public:
        words = [norm(s["text"][a:b]) for a,b in s["words"]]
        for j in range(len(words)-1):
            m = lookup.match(words, j)
            codes.append(-1 if m is None else (" ,;:.!?".index(m) if m else 0))
    codes = np.array(codes, dtype=np.int8)
    path = DATA / "migne_codes.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, codes)
    print("available", int((codes>=0).sum()), "of", len(codes), "marked", int((codes>0).sum()), flush=True)


if __name__ == "__main__":
    main()
