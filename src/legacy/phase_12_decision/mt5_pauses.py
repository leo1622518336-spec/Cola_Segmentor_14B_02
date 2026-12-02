"""Read unpunctuated Latin with the public mT5 restorer; measure pauses on two text-only decoder histories."""
from functools import lru_cache
import os
from pathlib import Path
import re

from common import DATA,HISTORY,ROOT,control_threads,read,save,sha,surfaces
control_threads()
import numpy as np
import torch
from transformers import AutoModelForSeq2SeqLM,AutoTokenizer
REV = "6ae1fb5182c9a9406f4d5a1c40356cdb0419763d"

BASE=Path(os.environ.get("PHASE12_MT5",ROOT/"assets/phase_12_decision/mt5_latin"))
CACHE=DATA/"mt5_latin"
WORD_WIDTH=288
EDGE_WIDTH=10
PUNCT=re.compile(r"[,;:.!?]")


@lru_cache(maxsize=1)
def source():
    lock=read(BASE/"source.json")
    assert lock["revision"]==REV and all((BASE/k).stat().st_size==f["size"] for k,f in lock["files"].items())
    dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tk=AutoTokenizer.from_pretrained(BASE,local_files_only=True,use_fast=False)
    m=AutoModelForSeq2SeqLM.from_pretrained(BASE,local_files_only=True,dtype=torch.bfloat16).to(dev).eval()
    vocab=tk.get_vocab();groups=[]
    for symbols in (",",";:","!.?",",;:.!?"):
        group=[i for tok,i in vocab.items() if tok.lstrip("▁") in tuple(symbols)]
        assert group
        groups.append(sorted(group))
    mark={p:vocab[p] if p in vocab else tk.encode(p,add_special_tokens=False)[-1] for p in ",;:.!?"}
    rng=np.random.RandomState(16303)
    proj=[torch.from_numpy((rng.normal(size=(m.config.d_model,96))/np.sqrt(m.config.d_model)).astype(np.float32)).to(dev)
          for _ in range(3)]
    return tk,m,dev,groups,mark,proj


def encode_word(tk,word):
    ids=tk.encode(word,add_special_tokens=False)
    if not ids:
        raise ValueError(f"A Latin token has no SentencePiece representation: {word!r}")
    return ids


def tokens(tk,row,mark):
    ws=[row["text"][a:b] for a,b in row["words"]]
    # The author's task prefix and lowercasing are part of the pretrained model.
    pre=tk.encode("punctuate: ",add_special_tokens=False)
    canon=[encode_word(tk,s.lower()) for s in ws]
    inp=list(pre);enc_end=[]
    for pieces in canon:
        inp.extend(pieces);enc_end.append(len(inp)-1)
    inp.append(tk.eos_token_id)
    words=[encode_word(tk,s) for s in ws]
    bare=[tk.pad_token_id];marked=list(bare);a=[];b=[]
    for k,pieces in enumerate(words):
        bare.extend(pieces);marked.extend(pieces);a.append(len(bare)-1);b.append(len(marked)-1)
        if k+1<len(ws):
            lo=row["words"][k][1];hi=row["words"][k+1][0]
            marks=PUNCT.findall(row["text"][lo:hi])
            if marks:
                marked.append(mark[marks[-1]])
    nxt=[w[0] for w in words[1:]]+[tk.eos_token_id]
    return inp,enc_end,bare,a,marked,b,nxt


def pad(seqs,pad_id,dev):
    width=max(map(len,seqs));ids=torch.full((len(seqs),width),pad_id,dtype=torch.long)
    mask=torch.zeros_like(ids)
    for j,s in enumerate(seqs):
        ids[j,:len(s)]=torch.tensor(s);mask[j,:len(s)]=1
    return ids.to(dev),mask.to(dev)


def pauses(hidden,lm,groups,following,scale):
    values=[]
    for states,word in zip(hidden.split(72),following.split(72)):
        logits=lm(states*scale).float();denom=logits.logsumexp(1)
        probs=[logits[:,g].logsumexp(1)-denom for g in groups]
        probs.append(logits.gather(1,word[:,None])[:,0]-denom)
        values.append(torch.stack(probs,1))
    return torch.cat(values)


@torch.inference_mode()
def encode_rows(rows):
    if not rows:
        return []
    tk,m,dev,groups,mark,proj=source()
    desc=[tokens(tk,r,mark) for r in rows]
    result=[None]*len(rows)
    order=sorted(range(len(rows)),key=lambda i:len(desc[i][0]))
    for start in range(0,len(order),12 if dev.type=="cuda" else 3):
        ids=order[start:start+(12 if dev.type=="cuda" else 3)]
        samples=[desc[i] for i in ids]
        inp,mask=pad([s[0] for s in samples],tk.pad_token_id,dev)
        if inp.shape[1]>1024:
            raise ValueError("Source exceeds the Latin restorer's trained 1024-subtoken limit")
        enc=m.encoder(input_ids=inp,attention_mask=mask,return_dict=True).last_hidden_state
        which=torch.tensor([j for j,s in enumerate(samples) for _ in s[1]],device=dev)
        enc_at=torch.tensor([v for s in samples for v in s[1]],device=dev)
        following=torch.tensor([v for s in samples for v in s[6]],device=dev)
        word=[enc[which,enc_at].float()@proj[0]];prob=[]
        for h,(seq,where) in enumerate(((2,3),(4,5)),1):
            dec,visible=pad([s[seq] for s in samples],tk.pad_token_id,dev)
            hidden=m.decoder(input_ids=dec,attention_mask=visible,encoder_hidden_states=enc,
                   encoder_attention_mask=mask,use_cache=False,return_dict=True).last_hidden_state
            pos=torch.tensor([v for s in samples for v in s[where]],device=dev)
            selected=hidden[which,pos]
            word.append(selected.float()@proj[h])
            scale=m.config.d_model**-.5 if m.config.tie_word_embeddings else 1.
            prob.append(pauses(selected,m.lm_head,groups,following,scale))
        word=torch.cat(word,1).cpu().numpy();prob=torch.cat(prob,1).cpu().numpy()
        k=0
        for i,s in zip(ids,samples):
            n=len(s[1])
            result[i]=(word[k:k+n].astype(np.float16),prob[k:k+n-1].astype(np.float16))
            k+=n
    return result


def build():
    CACHE.mkdir(exist_ok=True,parents=True)
    axis=surfaces();wp=np.r_[0,np.cumsum([len(s["words"]) for s in axis])];gp=wp-np.arange(len(wp))
    paths=[CACHE/"word.npy",CACHE/"gap.npy"];lock=CACHE/"manifest.json";axis_sha=sha(HISTORY/"hartel.jsonl")
    if lock.is_file():
        spec=read(lock)
        assert spec["axis"]==axis_sha and all(sha(p)==spec["arrays"][p.name] for p in paths)
        return
    state=CACHE/"progress.json";begin=0
    if state.is_file() and all(p.is_file() for p in paths) and read(state)["revision"]==REV and read(state)["axis"]==axis_sha:
        begin=read(state)["finished"]
    word,edge=[np.lib.format.open_memmap(p,"r+" if begin else "w+",np.float16,shape)
               for p,shape in zip(paths,((int(wp[-1]),WORD_WIDTH),(int(gp[-1]),EDGE_WIDTH)))]
    for start in range(begin,len(axis),250):
        data=encode_rows(axis[start:start+250])
        for i,(w,e) in enumerate(data,start):
            word[wp[i]:wp[i+1]]=w;edge[gp[i]:gp[i+1]]=e
        word.flush();edge.flush()
        save(state,dict(revision=REV,axis=axis_sha,finished=start+len(data)))
        print("Latin restorer",start+len(data),len(axis),flush=True)
    save(lock,dict(revision=REV,source=sha(BASE/"source.json"),axis=axis_sha,words=int(wp[-1]),gaps=int(gp[-1]),
         training_source="Latin Text Archive and Burchards Dekret Digital, as described by the model author",
         arrays={p.name:sha(p) for p in paths}))


if __name__=="__main__":
    build()
