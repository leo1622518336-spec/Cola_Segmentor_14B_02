"""Extract editorial labels from CSEL TEI prose and exclude native eight-word overlaps sentence by sentence."""
from collections import Counter,defaultdict
import gzip
import hashlib
import io
import json
import re
import unicodedata
import xml.etree.ElementTree as ET

from sources import DATA,HERE,OLD,REPORT,ROOT,digest,read,rows,write

EXT = ROOT / "assets/phase_12_prosody/punctuation"


STORE=DATA/"punctuation"
EVIDENCE=REPORT/"punctuation"
PLAN=HERE/"PUNCTUATION_SOURCES.json"
WORD=re.compile(r"[^\W\d_]+",re.UNICODE)
LATIN=re.compile("[a-z]+")
TRANSLATE=str.maketrans({"j":"i","v":"u","æ":"ae","œ":"oe","ſ":"s"})
SKIP={"note","head","fw","figure","bibl","biblStruct","listBibl","table","trailer","opener","closer",
      "argument","label","del","lg","l","gap","graphic"}
LINE="\u2424"


def norm(word):
    plain=word.casefold().translate(TRANSLATE)
    plain="".join(c for c in unicodedata.normalize("NFD",plain) if not unicodedata.combining(c))
    return plain if LATIN.fullmatch(plain) else ""


def grams(words):
    return zip(*(words[j:] for j in range(8)))


def native_grams():
    works=defaultdict(list)
    for s in rows(OLD/"hartel.jsonl"):
        works[s["work"]].extend(norm(s["text"][a:b]) for a,b in s["words"])
    return {g for w in works.values() for g in grams(w) if all(g)}


def tag(node):
    return node.tag.rsplit("}",1)[-1]


def render(el):
    t=tag(el)
    if t in SKIP:return " "
    if t=="lb":return "\u2060" if el.get("break")=="no" else LINE
    if t in {"pb","milestone","anchor"}:return ""
    if t in {"choice","app"}:
        for preferred in ("corr","reg","expan","lem","orig","sic","abbr"):
            pick=next((x for x in el if tag(x)==preferred),None)
            if pick is not None:return render(pick)
        return " "
    return (el.text or "")+"".join(render(x)+(x.tail or "") for x in el)


def paragraphs(el):
    t=tag(el)
    if t in SKIP or t in {"app","back","front"}:return
    if t=="p":
        text=render(el)
        text=re.sub(r"[-‐]\s*"+LINE+r"\s*","",text)
        text=re.sub(r"\s*[-‐]?\s*\u2060\s*","",text)
        yield text.replace(LINE," ")
        return
    for child in el:
        yield from paragraphs(child)


def extract(text,native,heldout,counts):
    spans=list(WORD.finditer(text))
    if not spans:return []
    words=[norm(s.group()) for s in spans]
    classes=[];end=[];noise=[]
    for i,word in enumerate(spans):
        gap=text[word.end():spans[i+1].start() if i+1<len(spans) else len(text)]
        classes.append(2 if any(v in gap for v in ".?!:;") else int("," in gap))
        end.append(any(v in gap for v in ".?!"))
        noise.append(not words[i] or len(words[i])>37 or any(v in gap for v in "|†‡�"))
    sent=[];current=0
    for do_end in end:
        sent.append(current);current+=int(do_end)
    nsent=sent[-1]+1
    bad_ocr={s for s,n in zip(sent,noise) if n}
    lengths=Counter(sent)
    bad_ocr.update(s for s,n in lengths.items() if n>400)
    bad_native=set();bad_held=set()
    for i,g in enumerate(grams(words)):
        if g in native:
            bad_native.update(sent[i:i+8])
        if g in heldout:
            bad_held.update(sent[i:i+8])
    counts.update(source_paragraphs=1,source_sentences=nsent,source_tokens=len(words),
                  removed_editorial_sentences_native_eightgram=len(bad_native),
                  removed_editorial_sentences_external_validation_eightgram=len(bad_held),
                  removed_editorial_sentences_ocr_or_non_latin=len(bad_ocr))
    excluded=bad_ocr|bad_native|bad_held
    counts["removed_editorial_sentences_union"]+=len(excluded)
    counts["retained_editorial_sentences"]+=nsent-len(excluded)
    result=[];i=0
    while i<len(words):
        if sent[i] in excluded:
            i+=1
            continue
        a=i
        while i<len(words) and sent[i] not in excluded:i+=1
        if i-a>=2:
            result.append((a,words[a:i],classes[a:i-1]))
    return result


def stream(path):
    with gzip.open(path,"rt",encoding="utf8") as fh:
        for line in fh:
            yield json.loads(line)


def rank(sid):
    return hashlib.sha256(("punct-12851-"+sid).encode()).hexdigest()[:16]


def build():
    plan=read(PLAN)
    sources=read(EXT/"selected_works.json")
    native=native_grams();external_validation=set()
    hold=set(plan["author_holdout"])
    per_author=defaultdict(list);ledger=[];samples={}
    base=STORE/"clean";base.mkdir(parents=True,exist_ok=True)
    for phase in ("validation","training"):
        for src in sources["sources"]:
            author=src["author_id"]
            if (author in hold)!=(phase=="validation"):continue
            rid=author+"."+src["work_id"]
            p=EXT/src["path"]
            assert digest(p)==src["sha256"]
            root=ET.parse(p).getroot()
            body=root.find(".//{*}body")
            editions=[d for d in body if tag(d)=="div" and d.get("type")=="edition"]
            if len(editions)!=1:raise ValueError((rid,len(editions)))
            q=base/(rid+".jsonl.gz")
            counts=Counter();example=None
            temp=q.with_suffix(".partial")
            with temp.open("wb") as raw,gzip.GzipFile(filename="",mode="wb",fileobj=raw,mtime=0,compresslevel=4) as gz:
                for par,text in enumerate(paragraphs(editions[0])):
                    for a,words,ys in extract(text,native,external_validation if phase=="training" else set(),counts):
                        sid=f"{rid}.{par}.{a}"
                        if phase=="validation":external_validation.update(grams(words))
                        cls=Counter(ys)
                        counts.update(retained_runs=1,tokens_in_runs=len(words),join=cls[0],comma=cls[1],strong=cls[2])
                        record={"id":sid,"w":words,"y":ys}
                        gz.write((json.dumps(record,separators=(",",":"))+"\n").encode())
                        per_author[author].append((rank(sid),sid,len(words),[cls[0],cls[1],cls[2]]))
                        if example is None and len(words)>=20:
                            example={"words":words[:35],"gold_after":ys[:min(34,len(ys))]}
            temp.replace(q)
            samples[rid]=example
            ledger.append({"id":rid,"phase":phase,"author":src["author"],"title":src["title"],
                           "counts":dict(counts),"clean_sha256":digest(q),"source_sha256":src["sha256"]})
    choice={};used=defaultdict(Counter)
    for author,items in sorted(per_author.items()):
        phase="validation" if author in hold else "training"
        cap=plan["max_validation_words_per_author"] if phase=="validation" else plan["max_train_words_per_author"]
        selected=[];n=0
        for _,sid,length,cls in sorted(items):
            if n+length>cap:continue
            selected.append(sid);n+=length
            used[phase].update(join=cls[0],comma=cls[1],strong=cls[2],tokens=length,runs=1)
        choice[author]={"phase":phase,"tokens":n,"selected_runs":selected}
    write(STORE/"selection.json",choice)
    audits=Counter()
    for s in ledger:
        p=base/(s["id"]+".jsonl.gz")
        for r in stream(p):
            assert len(r["y"])+1==len(r["w"]) and set(r["y"])<={0,1,2}
            for g in grams(r["w"]):
                if g in native:audits["native_overlap"]+=1
                if s["phase"]=="training" and g in external_validation:audits["external_validation_overlap"]+=1
                audits["audited_eightword_windows"]+=1
    assert not audits["native_overlap"] and not audits["external_validation_overlap"]
    write(EVIDENCE/"corpus.json",{"plan":digest(PLAN),"source_index":digest(EXT/"selected_works.json"),
        "native_text":digest(OLD/"hartel.jsonl"),"distinct_native_8grams":len(native),
        "distinct_external_validation_8grams":len(external_validation),"audited":dict(audits),
        "selected":{phase:dict(v) for phase,v in used.items()},"works":ledger,"training_run_selection":digest(STORE/"selection.json")})
    write(EVIDENCE/"extraction_examples.json",samples)
    print("punctuation corpus",len(ledger),dict(used),dict(audits),flush=True)


if __name__=="__main__":
    probe=Counter()
    a="ante hoc manet. una duo tres quattuor quinque sex septem octo nunc cadunt. deinde hic manet."
    forbidden={("una","duo","tres","quattuor","quinque","sex","septem","octo")}
    result=extract(a,forbidden,set(),probe)
    assert len(result)==2 and probe["removed_editorial_sentences_native_eightgram"]==1
    build()
