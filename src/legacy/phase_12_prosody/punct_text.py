"""Independent punctuation probabilities, or their fixed grammar-colon fusion, from fresh Latin prose."""
from argparse import ArgumentParser
from pathlib import Path
import os
os.environ["OMP_WAIT_POLICY"]="PASSIVE";os.environ["KMP_BLOCKTIME"]="0"

from punct_corpus import EVIDENCE,STORE,WORD,norm
from punct_model import OUT,load_model,predict_runs
from sources import GROUPS,SOURCES,key,read,write,digest
import numpy as np
import torch
from threadpoolctl import threadpool_limits


def logp_words(words,enc,net):
    values,=predict_runs(net,[("new_text",enc.encode([norm(w) for w in words]),None)])
    return values


def punctuation_text(text,enc,net):
    matches=list(WORD.finditer(text))
    lp=logp_words([s.group() for s in matches],enc,net)
    return {"classes":["join","comma","strong"],"words":[[m.start(),m.end()] for m in matches],
        "gaps_after_word":[{"after":i+1,"probabilities":np.exp(v).tolist()} for i,v in enumerate(lp)]}


def colons_text(text,fold,enc,net,roman=False):
    from grammar_adjacent_text import linear
    from grammar_adjacent import ORIGINAL
    from predict import (raw_features,counters,grammar_matrix,get_models,sentence_axes,form,
                         lexical_readings,quantity_features,vocabulary)
    from spans import Sentence
    parent,matched,weights,decoder=get_models("grammar_spans",fold)
    cal=read(OUT/"calibration"/f"train_{key(GROUPS-{fold})}.json")
    assert set(parent["groups"])==set(cal["train"]) and fold not in cal["train"]
    learner,mix,cost=decoder
    records=[]
    for start,end,axis in sentence_axes(text,roman):
        s=text[start:end]
        records.append({"sid":str(len(records)),"start":start,"end":end,"text":s,"words":axis,"forms":[s[a:b] for a,b in axis]})
    if not records:
        return {"fold":fold,"training":cal["train"],"model":"external_punctuation_grammar","sentences":[]}
    tokens=[w for r in records for w in r["forms"]]
    restored=logp_words(tokens,enc,net)
    forms={form(w) for w in tokens};lex=lexical_readings(forms,vocabulary(forms))
    cursor=0;output=[]
    for r in records:
        surface=r["text"];axis=r["words"];words=r.pop("forms");n=len(words)
        lp=restored[cursor:cursor+n-1];cursor+=n
        if n<=1:
            routes=[[],[]];native_logit=[]
        else:
            marks=counters(words)
            flags=[(marks==j)*4 for j in range(-1,7)]
            quantity=quantity_features([form(w) for w in words],lex)
            raw=raw_features(surface,axis);m6=raw@matched[:-1]+matched[-1]
            m=linear(np.column_stack((raw,*flags)),weights["latin_migne"])
            q=linear(np.column_stack((raw,quantity,*flags)),weights["quantity_migne"])
            g=grammar_matrix(r,marks,quantity)@weights["grammar"]
            root=np.column_stack((m6,m,q,g));aug=np.column_stack((root,lp[:,1:]-lp[:,:1]))
            zz=[root@np.asarray(cal["control"]["w"])+cal["control"]["b"],
                aug@np.asarray(cal["candidate"]["w"])+cal["candidate"]["b"]]
            unit=Sentence(surface,axis);routes=[]
            for z in zz:
                base,rows,x=unit.evidence(z);post=base.copy()
                if len(rows):post[rows]=learner.predict_proba(x)[:,1]
                routes.append(unit.decode(unit.reward(base,post,[(mix,cost)]))[0])
            native_logit=zz[1].tolist()
        offsets=[0,*[axis[k][0] for k in routes[1]],len(surface)]
        output.append({**r,"restored_punctuation_logp":lp.tolist(),"control_cut_after":routes[0],
            "cut_after":routes[1],"native_calibrated_logit":native_logit,
            "segments":[surface[a:b] for a,b in zip(offsets,offsets[1:])]})
    assert cursor==len(tokens)
    return {"fold":fold,"training":cal["train"],"model":"external_punctuation_grammar","sentences":output}


def verify_letter(enc,net):
    from adjacent_run import WorkGroups
    from grammar_adjacent import ORIGINAL
    work="epistula26";f=3
    p=SOURCES/work/"body.txt";text=p.read_text(encoding="utf-8-sig")
    raw=colons_text(text,f,enc,net)
    output=EVIDENCE/"epistula26_raw_predictions.json";write(output,raw)
    raw=read(output)
    exp=WorkGroups()
    def forbidden(*_):raise AssertionError("fresh text validation cannot access reference labels")
    exp.gold=forbidden
    which=[i for i,s in enumerate(exp.h) if s["work"]==work]
    with np.load(OUT/f"fold{f}/predictions.npz") as rich,np.load(ORIGINAL/f"fold{f}/predictions.npz") as ctl:
        ids,ptr,cut=(rich[k] for k in ("sentence","indptr","cut"));zero=ctl["cut"]
        assert np.array_equal(ids,ctl["sentence"]) and np.array_equal(ptr,ctl["indptr"])
    with np.load(STORE/"native_external_scores.npz") as frozen:
        allptr=frozen["indptr"];all_lp=frozen["logp"]
    local={int(i):j for j,i in enumerate(ids)};ngap=nseg=0;maxerr=0.
    assert len(which)==len(raw["sentences"])
    for i,r in zip(which,raw["sentences"]):
        h=exp.h[i];j=local[i]
        assert r["text"]==h["text"] and r["words"]==h["words"] and [r["start"],r["end"]]==[h["start"],h["end"]]
        s=slice(ptr[j],ptr[j+1])
        assert np.array_equal(np.flatnonzero(cut[s])+1,r["cut_after"])
        assert np.array_equal(np.flatnonzero(zero[s])+1,r["control_cut_after"])
        z=all_lp[allptr[i]:allptr[i+1]]
        if len(z):maxerr=max(maxerr,float(abs(z-np.asarray(r["restored_punctuation_logp"])).max()))
        assert "".join(r["segments"])==h["text"]
        ngap+=len(z);nseg+=len(r["segments"])
    plain=[m.group() for m in WORD.finditer(text)]
    variant=": ! , ".join(w.upper() if i%2 else w.lower() for i,w in enumerate(plain))
    a=punctuation_text(text,enc,net);b=punctuation_text(variant,enc,net)
    assert a["gaps_after_word"]==b["gaps_after_word"] and maxerr<1e-6
    write(EVIDENCE/"epistula26_restored_punctuation.json",{"source_sha256":digest(p),**a})
    evidence={"source":str(p.name),"source_sha256":digest(p),"model":digest(OUT/"external.pt"),"output":digest(output),
        "work":work,"fold":f,"sentences":len(which),"gaps":ngap,"predicted_colons":nseg,
        "fully_recomputed_native_and_external_components":True,"original_and_candidate_sheets_match":True,
        "punctuation_case_invariant_for_all_external_gaps":True,"max_external_source_error":maxerr}
    write(EVIDENCE/"full_text_replay.json",evidence)
    print(evidence,flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("mode",choices=("punctuation","colons","verify-letter"))
    p.add_argument("--input",type=Path);p.add_argument("--output",type=Path)
    p.add_argument("--fold",type=int,choices=range(4),default=3);p.add_argument("--roman-ordinals",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    with threadpool_limits(1):
        encoder,model=load_model()
        if args.mode=="verify-letter":verify_letter(encoder,model)
        else:
            if not args.input or not args.output:p.error("--input and --output are required for new text")
            body=args.input.read_text(encoding="utf-8-sig")
            record=(punctuation_text(body,encoder,model) if args.mode=="punctuation" else
                    colons_text(body,args.fold,encoder,model,args.roman_ordinals))
            write(args.output,record)
