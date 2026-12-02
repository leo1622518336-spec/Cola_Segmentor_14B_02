"""Unlabelled word quantity, stress and suffix-pattern features for candidate divisions."""
from collections import defaultdict
from functools import lru_cache
import gzip
import re
import sys
import unicodedata
from common import DATA, ROOT, control_threads, save, sha, surfaces, work_index
control_threads()
import numpy as np

sys.path.insert(1,str(ROOT / "src/legacy/workbench"))
from scripts.annotate_rhythm_pilot import analyze_word
from rhythm_groth import ACCENTS, LEXICAL_QUE, QUANTITIES, WEAK

WORDLIST = ROOT / "assets/phase_12_decision/macronizer/macrons.txt.gz"
EXPECTED = "114a35485104e38b095e5a4bb862b0a8a62f242867ef28c865bc7bfd30df8b43"
LONG = dict(zip("aeiouy","āēīōūȳ"))
TRANS = str.maketrans("vj","ui")
QUANTITY_TERMS = [np.fromiter((c=="-" for c in p[:-1]),bool) for _,p in QUANTITIES]
QUANTITY_NAMES = [name for name,_ in QUANTITIES]
JOINT_INDICES = [QUANTITY_NAMES.index(name) for name in ("1","2","3","1²")]


def form(x):
    return "".join(c for c in unicodedata.normalize("NFD",x.lower()) if not unicodedata.combining(c)).translate(TRANS)


def vocabulary(forms):
    assert sha(WORDLIST)==EXPECTED
    found = defaultdict(set)
    with gzip.open(WORDLIST, "rt", encoding="utf8") as f:
        for line in f:
            cols=line.rstrip().split("\t")
            if len(cols)!=4:
                continue
            w,_,_,m=cols
            if w in forms:
                plain = re.sub(r"[_^]","",m).lower()
                if form(plain) == w:
                    found[w].add(m.lower())
    return found


@lru_cache(90000)
def reading(marked):
    word = re.sub(r"([aeiouy])_", lambda m: LONG[m[1]], marked.replace("^","")).replace("_","")
    a = analyze_word(word)
    q = tuple(1. if u==["-"] else .5 if len(u)>1 else 0. for u in a["syllable_quantity_within_word"])
    if not q:
        q=(.5,)
    n=len(q)
    if word.endswith("que") and form(word) not in LEXICAL_QUE:
        accent=max(n-2,0)
    else:
        accent=max(0,n-2 if n<=2 or q[-2]>=.5 else n-3)
    return q, accent


def lexical_readings(names, lookup):
    result={}
    for name in names:
        options=lookup.get(name)
        if options:
            vals=sorted(set(reading(s) for s in options))
        else:
            approximation=re.sub(r"^u(?=[aeiou])|(?<=[aeiou])u(?=[aeio])","v",name)
            approximation=re.sub(r"^i(?=[aeiou])|(?<=[aeou])i(?=[aeiou])","j",approximation)
            vals=[reading(approximation)]
        # Different syllabifications are possible. Select the modal length
        # and retain average syllable length/stress over all readings of that length.
        lengths=[len(q) for q,_ in vals]
        n=max(sorted(set(lengths)),key=lengths.count)
        same=[(q,k) for q,k in vals if len(q)==n]
        q=np.array([q for q,_ in same],float).mean(0)
        ac=np.mean([np.arange(n)==k for _,k in same],axis=0)
        result[name]=(q,ac,bool(options),len(vals),name not in WEAK)
    return result


def features(words, lexicon):
    seq=[lexicon[w] for w in words]
    lengths=np.asarray([len(s[0]) for s in seq])
    ends=np.cumsum(lengths)
    q=np.r_[np.full(10,.5),np.concatenate([s[0] for s in seq])]
    ac=np.r_[np.zeros(10),np.concatenate([s[1] for s in seq])]
    stress=np.r_[np.zeros(10),np.concatenate([s[1]*s[4] for s in seq])]
    boundary=np.zeros(len(q))
    boundary[9+ends]=1
    gaps=np.arange(len(ends)-1)
    indices=ends[:-1,None]+np.arange(10)
    suffix=q[indices]
    a=stress[indices]
    accent=np.column_stack([a[:,-t-1]*a[:,-(d+t+2)] for d,t in ACCENTS])
    quant=[]
    for terms in QUANTITY_TERMS:
        width=len(terms)+1
        vals=suffix[:,-width:-1]
        quant.append(np.prod(np.where(terms,vals,1-vals),axis=1)*(ends[:-1]>=width))
    quant=np.column_stack(quant)
    word=[[0.]*8]
    for qty,accent_word,known,alternatives,strong in seq:
        dist=accent_word @ np.arange(1,len(qty)+1)[::-1]
        word.append([min(len(qty),9),dist,qty[0],qty[-1],qty[-2] if len(qty)>1 else .5,
                     float(known),min(alternatives,5),float(strong)])
    word=np.asarray(word)
    return np.column_stack((suffix[:,-8:-1],a[:,-8:],ac[indices[:,-7:]],boundary[indices[:,-8:]],
                            word[gaps],word[gaps+1],word[gaps+2],word[np.minimum(gaps+3,len(seq))],
                            accent,quant,accent*quant[:,JOINT_INDICES],np.square(suffix[:,-8:-1]-.5))).astype(np.float32)


def main():
    public=surfaces(auxiliary=True)
    forms=[[form(s["text"][a:b]) for a,b in s["words"]] for s in public]
    vocab={w for items in forms for w in items}
    lookup=vocabulary(vocab)
    lexicon=lexical_readings(vocab,lookup)
    by=work_index(public)
    coverage={}
    out=DATA/"quantity"
    out.mkdir(parents=True,exist_ok=True)
    for w,idx in by.items():
        vectors=[features(forms[i],lexicon) for i in idx if len(forms[i])>1]
        matrix=np.vstack(vectors)
        approx=[token for i in idx for token in forms[i]]
        coverage[w]=dict(words=len(approx),dictionary=sum(s in lookup for s in approx),n=len(matrix))
        np.save(out/(w+".npy"),matrix)
    save(out/"coverage.json",dict(source_sha256=EXPECTED,forms=len(vocab),attested_forms=len(lookup),works=coverage))
    print(len(vocab),len(lookup),sum(c["dictionary"] for c in coverage.values()),flush=True)


if __name__=="__main__":
    main()
