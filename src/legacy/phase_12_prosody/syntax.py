"""UDPipe dependency topology for any prospective Hartel word interval."""
from __future__ import annotations

from collections import defaultdict
import json
import re
import sys
from pathlib import Path

from sources import HERE, ROOT, OLD, DATA, read, rows, write, digest
from fetch_parser import EXT, MODELNAME
from spans import layout, prefix
import numpy as np

BINDING = ROOT/"assets/phase_2_local_c/runtime-udpipe"
sys.path.insert(1,str(BINDING))
from ufal.udpipe import Model, Sentence as UDSentence

GAP_TOKENS = re.compile(r"\d+|[^\w\s]",re.UNICODE)
ARGUMENT = {"nsubj","csubj","obj","iobj","obl","ccomp","xcomp"}
CLAUSE = {"advcl","ccomp","csubj","acl","xcomp","conj","parataxis","root"}
MODIFIER = {"case","det","amod","nmod","nummod","compound","fixed","flat","goeswith","aux","cop"}
EDGE_FEATURES = ["internal_edges","heads_left","heads_right","outside_children_left","outside_children_right",
                 "component_roots","component_finite_roots","component_clause_roots","broken_modifier_heads",
                 "broken_argument_heads","broken_coord_heads","missing_modifier_children","missing_argument_children",
                 "missing_clausal_children","connected","closed_subtree","exact_full_subtree","exact_trimmed_subtree",
                 "exact_finite_subtree","exact_nominal_subtree","finite_predicates","participles","infinitives",
                 "nominals","subjects","objects","coordinators","subordinators","case_markers",
                 "min_depth","root_depth_start","root_depth_end","starts_clause_root","ends_clause_root",
                 "starts_modifier","ends_modifier","aligned_pos_prefix","aligned_rel_prefix","aligned_pos_suffix",
                 "aligned_case_at_left","aligned_case_at_right","aligned_number_at_left","aligned_verbform_at_left",
                 "repeated_lemma_at_left","repeated_lemma_at_right","adjacent_conj_to_head"]


def tokens(text, offsets):
    result=[]
    mapping=[]
    previous=0
    for i,(a,b) in enumerate(offsets):
        for m in GAP_TOKENS.finditer(text,previous,a):
            result.append(m.group())
            mapping.append(-1)
        result.append(text[a:b])
        mapping.append(i)
        previous=b
    for m in GAP_TOKENS.finditer(text,previous):
        result.append(m.group())
        mapping.append(-1)
    return result,mapping


def parse(model,text,offsets):
    forms,positions=tokens(text,offsets)
    sent=UDSentence()
    for form in forms:
        sent.addWord(form)
    if not model.tag(sent,Model.DEFAULT) or not model.parse(sent,Model.DEFAULT):
        raise RuntimeError("UDPipe could not tag and parse the supplied Hartel sentence")
    ids=[-1,*positions]
    result=[]
    for j,pos in enumerate(positions,1):
        if pos<0:
            continue
        w=sent.words[j]
        head=w.head
        visited={j}
        while head>0 and ids[head]<0:
            if head in visited:
                raise ValueError("cycle through punctuation")
            visited.add(head)
            head=sent.words[head].head
        result.append([ids[head] if head>0 else -1,w.upostag,w.deprel.split(":")[0],w.feats,w.lemma])
    if len(result)!=len(offsets):
        raise ValueError("parser did not recover the Hartel lexical axis")
    return result


def lcp(seq):
    n=len(seq)
    arr=np.asarray(seq)
    tail=np.zeros((n+1,n+1),np.int16)
    for i in range(n-1,-1,-1):
        tail[i,:n]=(arr==arr[i])*(1+tail[i+1,1:])
    return tail


def features(nodes):
    n=len(nodes)
    left,end,_=layout(n)
    heads=np.array([r[0] for r in nodes],dtype=np.int16)
    if not np.all((heads>=-1)&(heads<n)):
        raise ValueError("dependency head outside the word axis")
    pos=np.array([r[1] for r in nodes])
    rel=np.array([r[2] for r in nodes])
    morph=[dict(f.split("=",1) for f in r[3].split("|") if "=" in f) for r in nodes]
    lemma=np.array([r[4] for r in nodes]+["<END>"])
    form=np.array([x.get("VerbForm","") for x in morph])
    case=np.array([x.get("Case","") for x in morph]+[""])
    number=np.array([x.get("Number","") for x in morph]+[""])
    finite=(form=="Fin") | np.array([pos[i] in ("VERB","AUX") and "Mood" in m for i,m in enumerate(morph)])
    clause=np.isin(rel,list(CLAUSE))
    modifier=np.isin(rel,list(MODIFIER))
    argument=np.isin(rel,list(ARGUMENT))
    conj=rel=="conj"
    one=np.ones(n,dtype=bool)
    length=end-left
    # Rectangles over (dependent, parent) positions recover exact membership
    # and severed arcs without assuming the tree is projective.
    def bounds(which):
        mat=np.zeros((n+1,n+1),np.int16)
        dep=np.flatnonzero(which&(heads>=0))
        mat[dep+1,heads[dep]+1]=1
        mat=np.cumsum(np.cumsum(mat,axis=0,dtype=np.int16),axis=1,dtype=np.int16)
        inside=mat[end,end]-mat[left,end]-mat[end,left]+mat[left,left]
        ext_heads=prefix(which)[end]-prefix(which)[left]-inside
        ext_child=(mat[n,end]-mat[n,left])-inside
        return mat,inside,ext_heads,ext_child
    grid,internal,roots,children=bounds(one)
    heads_left=grid[end,left]-grid[left,left]
    heads_right=(grid[end,n]-grid[left,n])-(grid[end,end]-grid[left,end])
    children_left=grid[left,end]-grid[left,left]
    children_right=(grid[n,end]-grid[n,left])-(grid[end,end]-grid[end,left])
    finite_roots=bounds(finite)[2]
    _,_,clause_roots,clause_children=bounds(clause)
    _,_,mod_roots,mod_children=bounds(modifier)
    _,_,arg_roots,arg_children=bounds(argument)
    conj_roots=bounds(conj)[2]
    dependents=defaultdict(list)
    for j,parent in enumerate(heads):
        dependents[int(parent)].append(j)
    flags={name:np.zeros((n,n+1),dtype=bool) for name in ("full","trim","finite","nominal")}
    def mark(indices,kinds):
        a,b=min(indices),max(indices)+1
        if b-a==len(indices):
            for kind in kinds:
                flags[kind][a,b]=True
    for root in range(n):
        for trimmed in (False,True):
            stack=[root]
            reached=set()
            while stack:
                node=stack.pop()
                if node in reached:
                    raise ValueError("cyclic parse")
                reached.add(node)
                for child in dependents[node]:
                    if not trimmed or rel[child] not in {"conj","parataxis","advcl","ccomp","acl","csubj"}:
                        stack.append(child)
            kinds=["trim" if trimmed else "full"]
            if finite[root]:
                kinds.append("finite")
            if pos[root] in {"NOUN","PROPN","PRON","ADJ"}:
                kinds.append("nominal")
            mark(reached,kinds)
    d=np.zeros(n,dtype=np.int16)
    for i in range(n):
        parent=heads[i]
        while parent>=0:
            d[i]+=1
            if d[i]>n:
                raise ValueError("cyclic parse")
            parent=heads[parent]
    depth=np.where(np.arange(n)[None,:]>=np.arange(n)[:,None], d[None,:], np.iinfo(np.int16).max)
    min_depth=np.minimum.accumulate(depth,axis=1)[left,end-1]
    def count(mask):
        p=prefix(mask)
        return p[end]-p[left]
    def same(a,b,values):
        return (values[a]!="") & (values[a]==values[b])
    ppos=lcp(pos)
    prel=lcp(rel)
    p_rev=lcp(pos[::-1])
    right_form=np.r_[form,np.array([""])]
    right_lex=(end<n)&(lemma[left]==lemma[end])
    rev_lex=(left>0)&(lemma[end-1]==lemma[np.maximum(left-1,0)])
    j=np.minimum(end,n-1)
    adj=(end<n)&conj[j]&(heads[j]>=left)&(heads[j]<end)
    vals=[internal,heads_left,heads_right,children_left,children_right,roots,finite_roots,clause_roots,
          mod_roots,arg_roots,conj_roots,mod_children,arg_children,clause_children,roots==1,
          (roots==1)&(children==0), *(flags[k][left,end] for k in ("full","trim","finite","nominal")),
          count(finite),count(form=="Part"),count(form=="Inf"),count(np.isin(pos,["NOUN","PRON","PROPN"])),
          count(np.isin(rel,["csubj","nsubj"])),count(np.isin(rel,["obj","iobj"])),count(pos=="CCONJ"),
          count(pos=="SCONJ"),count(rel=="case"),min_depth,d[left],d[end-1],clause[left],clause[end-1],
          modifier[left],modifier[end-1],np.minimum(length,ppos[left,end]),np.minimum(length,prel[left,end]),
          np.minimum(length,p_rev[n-end,n-left]),same(left,end,case),
          (left>0)&same(end-1,np.maximum(left-1,0),case),same(left,end,number),same(left,end,right_form),
          right_lex,rev_lex,adj]
    if len(vals)!=len(EDGE_FEATURES):
        raise ValueError("candidate feature layout changed")
    return np.column_stack(vals).astype(np.int16)


def prepare():
    texts=rows(OLD/"hartel.jsonl")
    folder=DATA/"udpipe_proiel"
    folder.mkdir(exist_ok=True)
    source=read(EXT/"model_source.json")
    modelsha=digest(EXT/MODELNAME)
    assert source["files"][MODELNAME]["sha256"]==modelsha
    model=Model.load(str(EXT/MODELNAME))
    if model is None:
        raise RuntimeError("pinned UDPipe model could not be loaded")
    ws=defaultdict(list)
    for r in texts:
        ws[r["work"]].append(r)
    for w,rr in ws.items():
        p=folder/(w+".jsonl")
        if p.exists():
            continue
        tmp=p.with_suffix(".partial")
        with tmp.open("w",encoding="utf-8",newline="\n") as f:
            for h in rr:
                nodes=parse(model,h["text"],h["words"])
                f.write(json.dumps(dict(sid=h["sid"],nodes=nodes),ensure_ascii=False,separators=(",",":"))+"\n")
        tmp.replace(p)
        print("UDPipe",w,len(rr),flush=True)
    total=sum(len(h["words"])*(len(h["words"])+1)//2 for h in texts)
    mat_path=DATA/"syntax_geometry.npy"
    tmp_path=DATA/"syntax_geometry.partial.npy"
    all_nodes={r["sid"]:r["nodes"] for w in ws for r in rows(folder/(w+".jsonl"))}
    assert len(all_nodes)==len(texts)
    mat=np.lib.format.open_memmap(tmp_path,mode="w+",dtype=np.int16,shape=(total,len(EDGE_FEATURES)))
    cursor=0
    for h in texts:
        nodes=all_nodes[h["sid"]]
        assert len(nodes)==len(h["words"])
        x=features(nodes)
        mat[cursor:cursor+len(x)]=x
        cursor+=len(x)
    assert cursor==total
    mat.flush()
    del mat
    tmp_path.replace(mat_path)
    write(DATA/"syntax_lock.json",dict(parser=source,binding="ufal.udpipe 1.4.0.1",
          binding_sha256=digest(next((BINDING/"ufal/udpipe").glob("_udpipe.*.pyd"))),
          hartel=digest(OLD/"hartel.jsonl"),script=digest(Path(__file__)),fields=EDGE_FEATURES,
          matrices=digest(mat_path),shape=[total,len(EDGE_FEATURES)],sentences=len(texts),
          word_count=sum(len(r["words"]) for r in texts),work_hashes={w:digest(folder/(w+".jsonl")) for w in ws}))
    print("lexical arcs",total,len(EDGE_FEATURES),flush=True)


if __name__=="__main__":
    prepare()
