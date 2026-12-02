"""Fine-tune the Latin restorer to reconstruct hidden divisions from the proposed reading on either side."""
from itertools import combinations
from common import HISTORY,MODEL,read,rows,save,sha,surfaces
from lora import AttentionAdapter
from mt5_pauses import BASE,PUNCT,encode_word,pad,source
from mT5_pool import pool
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

OUT=MODEL/"mt5_editor"


def tokenize(m,row):
    tk=m.tk;words=[row["text"][a:b] for a,b in row["words"]]
    enc=[encode_word(tk,w.lower()) for w in words]
    dec=[encode_word(tk,w) for w in words];marks=[]
    for (_,a),(b,_) in zip(row["words"],row["words"][1:]):
        found=PUNCT.findall(row["text"][a:b]);marks.append(m.symbols[found[-1]] if found else -1)
    return (enc,dec,np.array(marks,int))


def masked_input(m,record,proposed,parity):
    words,surface,marks=record;src=m.prefix.copy();dec=[m.tk.pad_token_id]
    at=[];before=[];next_token=[];printed=[]
    for j,(s,t) in enumerate(zip(words,surface)):
        src.extend(s);dec.extend(t)
        if j==len(words)-1:continue
        if j%2==parity:
            at.append(len(src)-1);before.append(len(dec)-1);next_token.append(surface[j+1][0])
            printed.append(marks[j]>=0)
        elif proposed[j]:
            mark=marks[j] if marks[j]>=0 else m.comma
            src.append(int(mark));dec.append(int(mark))
    src.append(m.tk.eos_token_id)
    return src,dec,at,before,next_token,printed


class Editor(nn.Module):
    def __init__(self):
        super().__init__();self.tk,self.m,self.dev,groups,self.symbols,_=source()
        self.punctuation=groups[-1];self.comma=self.symbols[","]
        self.prefix=self.tk.encode("punctuate: ",add_special_tokens=False)
        self.m.requires_grad_(False)
        for stack in (self.m.encoder,self.m.decoder):
            for block in stack.block:
                for layer in block.layer:
                    for name in ("SelfAttention","EncDecAttention"):
                        attention=getattr(layer,name,None)
                        if attention is None:continue
                        for v in ("q","v"):setattr(attention,v,AttentionAdapter(getattr(attention,v)))
        self.head=nn.Linear(2*self.m.config.d_model+1,1).to(self.dev)
        self.reset()

    def reset(self):
        for mod in self.m.modules():
            if isinstance(mod,AttentionAdapter):mod.reset()
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)

    def weights(self):return {k:p for k,p in self.named_parameters() if p.requires_grad}

    def restore(self,path):
        weights=torch.load(path,map_location="cpu",weights_only=True);params=self.weights()
        assert weights.keys()==params.keys()
        with torch.no_grad():
            for n,p in params.items():p.copy_(weights[n])

    def forward(self,records,drafts):
        seq=[];which=[];at=[];before=[];next_token=[];printed=[];order=[];offset=0
        for r,d in zip(records,drafts):
            for parity in (0,1):
                if len(d)<=parity:continue
                s=masked_input(self,r,d,parity)
                which.extend([len(seq)]*len(s[2]));at.extend(s[2]);before.extend(s[3])
                next_token.extend(s[4]);printed.extend(s[5]);order.extend(range(offset+parity,offset+len(d),2))
                seq.append(s)
            offset+=len(d)
        if not seq:return torch.empty(0,device=self.dev)
        src,sm=pad([s[0] for s in seq],self.tk.pad_token_id,self.dev)
        dec,dm=pad([s[1] for s in seq],self.tk.pad_token_id,self.dev)
        enc=self.m.encoder(input_ids=src,attention_mask=sm,return_dict=True).last_hidden_state
        hidden=self.m.decoder(input_ids=dec,attention_mask=dm,encoder_hidden_states=enc,encoder_attention_mask=sm,
                              use_cache=False,return_dict=True).last_hidden_state
        batch=torch.tensor(which,device=self.dev)
        a=enc[batch,torch.tensor(at,device=self.dev)].float()
        h=hidden[batch,torch.tensor(before,device=self.dev)].float()
        if self.m.config.tie_word_embeddings:h=h*self.m.config.d_model**-.5
        W=self.m.lm_head.weight;following=torch.tensor(next_token,device=self.dev)
        odds=torch.logsumexp(h@W[self.punctuation].float().T,1)-(h*W[following].float()).sum(1)
        printed=torch.tensor(printed,device=self.dev,dtype=torch.float32)
        features=torch.cat((F.layer_norm(a,(a.shape[1],)),F.layer_norm(h,(h.shape[1],)),printed[:,None]),1)
        scores=.45*odds+self.head(features).squeeze(-1)+1.15*printed
        return scores[torch.tensor(np.argsort(order),device=self.dev)]


def batches(records,ids,rng=None):
    lengths=np.array([sum(map(len,records[i][0]))+len(records[i][2])+6 for i in ids])
    order=np.argsort(lengths+(rng.uniform(-8,8,len(ids)) if rng else 0),kind="stable")
    result=[];part=[];width=0
    for j in order:
        size=lengths[j]
        if part and (2*max(size,width)*(len(part)+1)>1250 or len(part)>=14):
            result.append(part);part=[];width=0
        part.append(ids[j]);width=max(size,width)
    if part:result.append(part)
    if rng:rng.shuffle(result)
    return result


def train(m,key,records,axis,answers):
    area=OUT/("train_"+key);weight=area/"adapter.pt";lock=area/"training.json";groups=list(map(int,key))
    if lock.exists():
        assert sha(weight)==read(lock)["weights"];m.restore(weight);return
    seed=26191+int(key);torch.manual_seed(seed);rng=np.random.default_rng(seed);m.reset();m.m.eval()
    ids=[i for i,r in enumerate(axis) if r["fold"] in groups and not answers[i]["reuse"] and
         any(v in (0,1) for v in answers[i]["y"])]
    opt=torch.optim.AdamW(m.weights().values(),lr=7e-5,weight_decay=.025);history=[]
    for epoch in range(3):
        losses=total=0.
        for ix in batches(records,ids,rng):
            inputs=[records[i] for i in ix];draft=[];target=[];weights=[]
            for i,r in zip(ix,inputs):
                y=np.array([-1 if x is None else x for x in answers[i]["y"]],np.int8)
                marked=r[2]>=0;proposed=marked.copy()
                if rng.random()<.70:
                    given=(y>=0)&(rng.random(len(y))<.76);proposed[given]=y[given]>0
                    noise=rng.random(len(y))<.035;proposed[noise]=~proposed[noise]
                draft.append(proposed);target.extend(y)
                weights.extend(np.where((y==1)&~marked,1.55,np.where((y==0)&marked,1.35,1.)))
            out=m(inputs,draft);y=torch.tensor(target,device=m.dev);valid=y>=0
            wt=torch.tensor(weights,device=m.dev,dtype=torch.float32)[valid]
            term=F.binary_cross_entropy_with_logits(out[valid],y[valid].float(),reduction="none")
            obj=(term*wt).sum()/wt.sum()
            opt.zero_grad(set_to_none=True);obj.backward();nn.utils.clip_grad_norm_(m.weights().values(),1.);opt.step()
            losses+=float(obj.detach())*int(valid.sum());total+=int(valid.sum())
        history.append(losses/total);assert np.isfinite(history[-1])
        print("Latin masked-division editor",key,epoch+1,int(total),history[-1],flush=True)
    area.mkdir(exist_ok=True,parents=True);tmp=weight.with_suffix(".partial.pt")
    torch.save({n:p.detach().cpu() for n,p in m.weights().items()},tmp);tmp.replace(weight)
    save(lock,dict(groups=groups,weights=sha(weight),source=sha(BASE/"source.json"),loss=history,known=int(total),
                   training_works=sorted({axis[i]["work"] for i in ids}),sentences=len(ids),epochs=3))


@torch.inference_mode()
def infer(m,records,ids):
    result={};m.eval()
    for ix in batches(records,ids):
        chosen=[records[i] for i in ix];draft=[r[2]>=0 for r in chosen]
        ptr=np.r_[0,np.cumsum(list(map(len,draft)))];series=[]
        for iteration in range(3):
            values=m(chosen,draft).float().cpu().numpy();series.append(values)
            draft=[values[a:b]>0 for a,b in zip(ptr,ptr[1:])]
        scores=np.column_stack(series)
        for i,a,b in zip(ix,ptr,ptr[1:]):result[i]=scores[a:b].copy()
    return result


def export(m,key,records,axis):
    for held in range(4):
        if str(held) in key:continue
        path=OUT/("train_"+key)/f"predict_{held}.npz"
        if path.exists():continue
        ids=[i for i,s in enumerate(axis) if s["fold"]==held];parts=infer(m,records,ids)
        tmp=path.with_suffix(".partial.npz")
        np.savez_compressed(tmp,sentence=ids,indptr=np.r_[0,np.cumsum([len(parts[i]) for i in ids])],
                            values=np.vstack([parts[i] for i in ids]));tmp.replace(path)


def archived(key,held,ids,ptr,joint=False):
    assert str(held) not in key
    def read_part(k):
        with np.load(OUT/("train_"+k)/f"predict_{held}.npz") as z:
            assert np.array_equal(ids,z["sentence"]) and np.array_equal(ptr,z["indptr"])
            return z["values"]
    scores=pool([read_part(g) for g in key],read_part(key) if joint else None)
    return {i:scores[a:b] for i,a,b in zip(ids,ptr,ptr[1:])}


def fresh(rows,key,joint=False):
    source.cache_clear()
    m=Editor().eval()
    try:
        records=[tokenize(m,r) for r in rows];ids=list(range(len(records)))
        def scored(k):
            area=OUT/("train_"+k);cfg=read(area/"training.json")
            assert cfg["groups"]==list(map(int,k)) and sha(area/"adapter.pt")==cfg["weights"]
            m.restore(area/"adapter.pt");return infer(m,records,ids)
        separate=[scored(g) for g in key];together=scored(key) if joint else None
        return [pool([s[i] for s in separate],together[i] if joint else None) for i in ids]
    finally:source.cache_clear()

