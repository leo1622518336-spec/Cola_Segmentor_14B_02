"""Blind local word matching against the 1700 Fell edition, EEBO–TCP A35527."""
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import argparse
import hashlib
import re
import sys
import unicodedata
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sources import DATA, OLD, REPORT, ROOT, digest, read, rows, write
import numpy as np

HERE = Path(__file__).resolve().parent
EXT = ROOT / "assets/phase_12_prosody/editions/fell1700"
STORE = DATA / "editions/fell1700"
EVIDENCE = REPORT / "editions/fell1700"
XML = EXT / "A35527.xml"
COMMIT = "58dbd9f194bc85349b078ed0f934e237b3d7c629"
FIXED = "469c0509554668eaaea9b4ab1410ddc1615049bb5ac9f079297cdf19c18b7cf2"
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
MARKS = " ,;:.!?"
PUNCT = re.compile(r"[,;:.!?]")
TRANS = str.maketrans({"v":"u", "j":"i", "æ":"ae", "œ":"oe", "ſ":"s"})
DIVISIONS = {4:"donatum", 6:"quirinum_preface", 8:"quirinum_1", 10:"quirinum_2",
    11:"quirinum_preface_3", 12:"quirinum_3", 13:"habitu", 14:"unitate", 15:"lapsis",
    16:"dominica", 17:"mortalitate", 18:"fortunatum_preface", 20:"fortunatum",
    21:"demetrianum", 22:"opere", 23:"patientiae", 24:"zelo"}


def fetch():
    import requests
    repo="textcreationpartnership/A35527"
    session=requests.Session()
    session.trust_env=False
    session.headers["User-Agent"]="ColometryResearch/1.0"
    url=f"https://api.github.com/repos/{repo}/git/trees/{COMMIT}"
    response=session.get(url,timeout=45)
    response.raise_for_status()
    tree=response.json()
    files=[]
    EXT.mkdir(parents=True,exist_ok=True)
    for item in tree["tree"]:
        if item["path"] not in {"A35527.xml","README.md"}:
            continue
        dest=EXT/item["path"]
        source=f"https://raw.githubusercontent.com/{repo}/{COMMIT}/{item['path']}"
        if not dest.exists():
            response=session.get(source,timeout=90)
            response.raise_for_status()
            dest.write_bytes(response.content)
        blob=dest.read_bytes()
        git=hashlib.sha1(f"blob {len(blob)}\0".encode()+blob).hexdigest()
        assert git==item["sha"]
        files.append({"path":dest.name,"url":source,"git_blob":git,"bytes":len(blob),"sha256":digest(dest)})
    assert digest(XML)==FIXED
    write(EXT/"source.json",{"commit":COMMIT,"tree":tree["sha"],"repository":repo,"files":files})


@lru_cache(maxsize=200000)
def normalize(word):
    plain=unicodedata.normalize("NFD",word.casefold().translate(TRANS))
    return "".join(c for c in plain if unicodedata.category(c)!="Mn")


def tag(node):
    return node.tag.rsplit("}",1)[-1]


def leaf_text(node):
    """Consume printed words and punctuation, leaving an explicit barrier for damaged text."""
    parts=[node.text or ""]
    for child in node:
        kind=tag(child)
        if kind in {"hi","salute","signed"}:
            parts.append(leaf_text(child))
        elif kind=="g":
            if child.get("ref") not in {"char:EOLhyphen","char:EOLunhyphen"}:
                parts.append("|")
        elif kind in {"gap","desc"}:
            parts.append("|")
        elif kind not in {"note","pb","head","trailer"}:
            parts.append("|")
        parts.append(child.tail or "")
    return "".join(parts)


def chunks():
    assert digest(XML)==FIXED
    body=ET.parse(XML).find(".//{*}body")
    assert len(body)==94 and body[26].get("type")=="epistles"
    units=[]
    for index,name in DIVISIONS.items():
        unit=body[index]
        for child in unit:
            if tag(child)=="p":
                units.append((name,child))
            if tag(child)=="list" and index in {8,10,12,20}:
                units.extend((name,c) for c in child if tag(c)=="item")
    letters=[c for c in body[26] if c.get("type")=="letter"]
    assert len(letters)==81
    for i,letter in enumerate(letters,1):
        units.extend((f"Fell_letter_{i:02d}",c) for c in letter if tag(c) in {"p","opener","closer"})
    for doc,unit in units:
        raw=leaf_text(unit).replace("&"," et ").replace("\xad","")
        for fragment in re.split(r"[|\u2022\ufffd]",raw):
            matches=list(WORD.finditer(fragment))
            if len(matches)<5:
                continue
            values=[]
            for left,right in zip(matches,matches[1:]):
                sep=fragment[left.end():right.start()]
                marks=set(PUNCT.findall(sep))
                if any(c.isdigit() for c in sep) or len(marks)>1:
                    values.append(-1)
                else:
                    values.append(MARKS.index(next(iter(marks))) if marks else 0)
            yield doc,[normalize(w.group()) for w in matches],values


class FellLookup:
    def __init__(self):
        self.parts=[]
        self.bigrams=defaultdict(list)
        for name,words,marks in chunks():
            index=len(self.parts)
            self.parts.append((name,words,marks))
            for j,pair in enumerate(zip(words,words[1:])):
                self.bigrams[pair].append((index,j))

    def gap(self,words,j):
        best=4
        readings=set()
        for d,k in self.bigrams.get((words[j],words[j+1]),()):
            _,source,marks=self.parts[d]
            left=0
            while left<10 and j>left and k>left and words[j-left-1]==source[k-left-1]:
                left+=1
            right=0
            while right<10 and j+2+right<len(words) and k+2+right<len(source) and words[j+2+right]==source[k+2+right]:
                right+=1
            length=left+2+right
            if length>=5 and length>=best:
                if length>best:
                    best=length
                    readings.clear()
                readings.add(marks[k])
        if len(readings)!=1 or -1 in readings:
            return -1,0
        return readings.pop(),best

    def codes(self,words):
        normalized=[normalize(w) for w in words]
        found=[self.gap(normalized,j) for j in range(len(normalized)-1)]
        result=np.asarray(found,dtype=np.int8).reshape(-1,2)
        return result[:,0],result[:,1]


@lru_cache(maxsize=1)
def default_lookup():
    return FellLookup()


def codes(words):
    """Return (punctuation_code, supporting_word_count) arrays for one original sentence."""
    return default_lookup().codes(words)


def project():
    ss=rows(OLD/"hartel.jsonl")
    lookup=default_lookup()
    gaps=np.r_[0,np.cumsum([len(s["words"])-1 for s in ss])]
    code=np.full(gaps[-1],-1,np.int8)
    support=np.zeros(len(code),np.int8)
    hartel=np.zeros(len(code),np.int8)
    for i,s in enumerate(ss):
        surface=s["text"];axis=s["words"]
        cut=slice(gaps[i],gaps[i+1])
        code[cut],support[cut]=lookup.codes([surface[a:b] for a,b in axis])
        mm=[PUNCT.search(surface[a:b]) for (_,a),(b,_) in zip(axis,axis[1:])]
        hartel[cut]=[MARKS.index(m.group()) if m else 0 for m in mm]
    p=STORE/"native_external_scores.npz"
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,sentence=np.arange(len(ss)),indptr=gaps,code=code,support=support)
    tmp.replace(p)
    write(p.with_suffix(".json"),{"sha256":digest(p),"xml":FIXED,"native_text":digest(OLD/"hartel.jsonl"),
        "extractor":digest(Path(__file__)),"classes":{"-1":"abstain","0":"none","1":",","2":";","3":":","4":".","5":"!","6":"?"},
        "support":"longest contiguous matching window, capped at ten flanking words on each side; zero for abstentions",
        "works":len({s["work"] for s in ss}),"sentences":len(ss),"gaps":len(code)})
    migfile=DATA.parent/"phase_12_decision/migne_codes.npy"
    mig=np.load(migfile,mmap_mode="r")[:len(code)]
    def summary(c,s,m,h):
        overlap=(c>=0)&(m>=0); ch=(c>=0)
        def confusion(x,y):
            return np.bincount(x.astype(int)*7+y,minlength=49).reshape(7,7).tolist()
        return {"gaps":len(c),"aligned":int(ch.sum()),"support5_7":int(((s>=5)&(s<8)).sum()),
            "support8plus":int((s>=8).sum()),"fell_marked":int((c>0).sum()),"both_fell_migne":int(overlap.sum()),
            "different_fell_migne":int(((c!=m)&overlap).sum()),
            "fell_only":int(((c>0)&(m==0)&overlap).sum()),"migne_only":int(((m>0)&(c==0)&overlap).sum()),
            "fell_only_unmarked_Hartel":int(((c>0)&(m==0)&(h==0)&overlap).sum()),
            "different_fell_hartel":int(((c!=h)&ch).sum()),"fell_by_migne":confusion(c[overlap],m[overlap]),
            "fell_by_hartel":confusion(c[ch],h[ch])}
    bywork={}
    for name in sorted({s["work"] for s in ss}):
        which=np.concatenate([np.arange(gaps[i],gaps[i+1]) for i,s in enumerate(ss) if s["work"]==name])
        bywork[name]=summary(code[which],support[which],mig[which],hartel[which])
    examples=[]
    used=Counter()
    for i,s in enumerate(ss):
        target=s["text"];words=[target[a:b] for a,b in s["words"]]
        for j,k in enumerate(range(gaps[i],gaps[i+1])):
            if support[k]<8 or mig[k]<0 or code[k]==mig[k]:
                continue
            pair=f"{code[k]},{mig[k]}"
            if used[pair]<2:
                examples.append({"sentence":i,"work":s["work"],"gap":j,"fell":int(code[k]),"migne":int(mig[k]),
                     "Hartel":int(hartel[k]),"support":int(support[k]),"left":words[max(0,j-3):j+1],
                     "right":words[j+1:j+5]})
                used[pair]+=1
    write(EVIDENCE/"alignment.json",{"source":FIXED,"raw_scores":digest(p),"migne_codes":digest(migfile),
          "source_fragments":len(lookup.parts),"source_words":sum(len(t[1]) for t in lookup.parts),
          "all":summary(code,support,mig,hartel),"by_work":bywork,"examples":examples})
    print({k:v for k,v in summary(code,support,mig,hartel).items() if not isinstance(v,list)},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("fetch","project"))
    opts=parser.parse_args()
    if opts.stage=="fetch":
        fetch()
    else:
        project()
