from collections import Counter
import re
from xml.etree import ElementTree

from common_trans import DATA, SOURCE, read, sha, write

OMIT={"note","pb","sync","milestone","index","aName"}
NUMBER=re.compile(r"^\s*\d+\s*[.:]\s*")
ENWORD=re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?",re.UNICODE)


def plain(node):
    parts=[node.text or ""]
    for child in node:
        if child.tag not in OMIT:
            parts.append(plain(child))
        parts.append(child.tail or "")
    return "".join(parts)


def roman(s):
    numbers=dict(i=1,v=5,x=10,l=50,c=100)
    s=s.lower().strip()
    if not s or any(c not in numbers for c in s):
        return None
    values=[numbers[c] for c in s]
    return sum(-v if j+1<len(values) and v<values[j+1] else v for j,v in enumerate(values))


def paragraphs(node):
    for child in node:
        if child.tag in OMIT:
            continue
        if child.tag=="p":
            if child.get("class") in ("c19","c20","c60"):
                text=" ".join(NUMBER.sub("",plain(child)).split())
                if text:
                    yield {"id":child.get("id"),"text":text}
        else:
            yield from paragraphs(child)


def prepare():
    path=SOURCE/"anf05.xml"
    assert sha(path)==read(SOURCE/"manifest.json")[path.name]["sha256"]
    root=ElementTree.parse(path)
    result=[]
    for tag in ("iv.iv","iv.v"):
        group=root.find(f".//div2[@id='{tag}']")
        for doc in group.findall('div3'):
            if 'elucidation' in (doc.get('title') or '').lower():
                continue
            pars=list(paragraphs(doc))
            if not pars:
                continue
            notes=[]
            for top in list(doc)[:4]:
                if top.tag=='p' and top.get('class') in ('c43','c46'):
                    notes.extend(' '.join(''.join(note.itertext()).split()) for note in top.iter('note'))
            match=re.search(r'Oxford\s+ed(?:ition)?\.?\s*[:.,;]?\s*Ep(?:istle)?\.?\s*([ivxlc]+)\b', ' '.join(notes),re.I)
            result.append(dict(id=doc.get('id'),kind='letter' if tag=='iv.iv' else 'treatise',title=doc.get('title'),
                               number=roman(doc.get('n','')),oxford_number=roman(match[1]) if match else None,
                               correspondence_note=notes,paragraphs=pars))
    write(DATA/'english.json',result)
    print(len(result),Counter(d['kind'] for d in result),sum(len(p['text'].split()) for d in result for p in d['paragraphs']),flush=True)


def words_and_marks(doc):
    text=' '.join(p['text'] for p in doc['paragraphs'])
    spans=list(ENWORD.finditer(text))
    words=[m.group() for m in spans]
    strength=[]
    for j,m in enumerate(spans):
        tail=text[m.end():spans[j+1].start() if j+1<len(spans) else len(text)]
        strength.append(3 if re.search(r'[.!?]',tail) else 2 if re.search(r'[;:—]',tail) else 1 if ',' in tail else 0)
    return words,strength


if __name__=='__main__':
    prepare()
