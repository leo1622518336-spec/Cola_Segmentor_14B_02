"""Fit an external-only neural punctuation restorer and apply it to untouched word sequences."""
import argparse
from collections import Counter,defaultdict
from functools import lru_cache
import os
from pathlib import Path
import time
import zlib
os.environ["OMP_WAIT_POLICY"]="PASSIVE";os.environ["KMP_BLOCKTIME"]="0"

from punct_corpus import STORE,EVIDENCE,norm,stream,WORD
from sources import HERE,MODELS,OLD,digest,read,rows,write
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from threadpoolctl import threadpool_limits


PLAN=HERE/"PUNCTUATION_MODEL.json"
OUT=MODELS/"punctuation"
PARS=read(PLAN)
ENC=PARS["encoding"];OPT=PARS["optimization"]
CENTER=ENC["center_gaps"];HALO=ENC["context_words"];WIDTH=CENTER+2*HALO+1


def selected():
    metadata=read(STORE/"selection.json")
    allow={s for r in metadata.values() for s in r["selected_runs"]}
    for p in sorted((STORE/"clean").glob("*.jsonl.gz")):
        phase=metadata[p.name.split(".")[0]]["phase"]
        for r in stream(p):
            if r["id"] in allow:
                yield phase,r


def hashpart(s,n):
    return zlib.crc32(s.encode("ascii"))%n+1


class Encoder:
    def __init__(self,vocab):
        self.vocab=vocab
    @lru_cache(maxsize=160000)
    def code(self,w):
        return (self.vocab.get(w,1),hashpart(w[-2:],1024),hashpart(w[-3:],4096),
                hashpart(w[:3],4096),hashpart(w[:4],8192),min(25,len(w))+1)
    def encode(self,words):
        return np.asarray([self.code(w) for w in words],dtype=np.int32).reshape(-1,6)


def vocabulary():
    freq=Counter()
    for phase,r in selected():
        if phase=="training":freq.update(r["w"])
    order=sorted((w for w,n in freq.items() if n>=ENC["minimum_frequency"]),key=lambda w:(-freq[w],w))[:ENC["vocabulary"]]
    mapping={w:i for i,w in enumerate(order,2)}
    write(OUT/"vocabulary.json",mapping)
    return mapping


class Restorer(nn.Module):
    def __init__(self,words):
        super().__init__()
        sizes=(words+2,1025,4097,4097,8193,27);dims=(40,8,12,10,10,5)
        self.emb=nn.ModuleList(nn.Embedding(n,d,padding_idx=0) for n,d in zip(sizes,dims))
        h=ENC["channels"]
        self.start=nn.Linear(sum(dims),h)
        self.layers=nn.ModuleList(nn.Conv1d(h,h,3,padding=d,dilation=d) for d in ENC["dilations"])
        self.norms=nn.ModuleList(nn.LayerNorm(h) for _ in ENC["dilations"])
        self.head=nn.Sequential(nn.Linear(3*h,h),nn.GELU(),nn.Dropout(.12),nn.Linear(h,3))
    def forward(self,x):
        word=x[:,:,0]
        if self.training:
            word=torch.where((torch.rand(word.shape,device=word.device)<.08)&(word>1),1,word)
        e=[self.emb[0](word)]+[self.emb[j](x[:,:,j]) for j in range(1,len(self.emb))]
        present=x[:,:,0:1].ne(0)
        h=F.gelu(self.start(torch.cat(e,-1)))*present
        for layer,norm_layer in zip(self.layers,self.norms):
            conv=F.gelu(layer(h.transpose(1,2)).transpose(1,2))
            h=norm_layer(h+F.dropout(conv,.10,self.training))*present
        left=h[:,HALO:HALO+CENTER];right=h[:,HALO+1:HALO+CENTER+1]
        return self.head(torch.cat((left,right,left*right),dim=-1))


def windows(runs):
    return [(i,a,min(CENTER,len(x)-1-a)) for i,(_,x,y) in enumerate(runs) for a in range(0,len(x)-1,CENTER)]


def batch(runs,positions):
    xs=np.zeros((len(positions),WIDTH,6),dtype=np.int32)
    ys=np.full((len(positions),CENTER),-100,dtype=np.int64)
    for j,(i,start,n) in enumerate(positions):
        _,x,y=runs[i]
        first=max(0,start-HALO);last=min(len(x),start+CENTER+HALO+1)
        off=first-(start-HALO)
        xs[j,off:off+last-first]=x[first:last]
        if y is not None:ys[j,:n]=y[start:start+n]
    return torch.from_numpy(xs),torch.from_numpy(ys)


@torch.inference_mode()
def predict_runs(model,runs):
    model.eval();positions=windows(runs)
    output=[np.empty((max(0,len(x)-1),3),dtype=np.float32) for _,x,_ in runs]
    step=OPT["batch"]
    for k in range(0,len(positions),step):
        group=positions[k:k+step]
        x,_=batch(runs,group)
        result=F.log_softmax(model(x),dim=-1).cpu().numpy()
        for j,(i,start,n) in enumerate(group):
            output[i][start:start+n]=result[j,:n]
    return output


def quality(logp,labels):
    from sklearn.metrics import average_precision_score,confusion_matrix
    guess=logp.argmax(axis=1)
    confusion=confusion_matrix(labels,guess,labels=[0,1,2])
    classes=[]
    for j,name in enumerate(("join","comma","strong")):
        t=int(confusion[j,j]);den=int(confusion[j,:].sum()+confusion[:,j].sum())
        classes.append({"name":name,"support":int(confusion[j].sum()),"argmax_f1":2*t/den if den else 0.,
                        "average_precision":float(average_precision_score(labels==j,logp[:,j]))})
    return {"gaps":len(labels),"nll":float(-logp[np.arange(len(labels)),labels].mean()),
            "accuracy":float((guess==labels).mean()),"confusion":confusion.tolist(),"classes":classes}


def load_model():
    receipt=read(OUT/"training.json")
    vocab=read(OUT/"vocabulary.json")
    assert digest(OUT/"external.pt")==receipt["weights"] and digest(OUT/"vocabulary.json")==receipt["vocabulary"]
    net=Restorer(len(vocab))
    net.load_state_dict(torch.load(OUT/"external.pt",map_location="cpu",weights_only=True))
    return Encoder(vocab),net.eval()


def train():
    OUT.mkdir(parents=True,exist_ok=True);EVIDENCE.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(OPT["seed"])
    rng=np.random.default_rng(OPT["seed"])
    vocab=vocabulary();enc=Encoder(vocab)
    runs=defaultdict(list)
    for phase,r in selected():
        runs[phase].append((r["id"],enc.encode(r["w"]),np.asarray(r["y"],dtype=np.int8)))
    trainrows=runs["training"];dev=runs["validation"]
    blocks=windows(trainrows)
    y=np.concatenate([q[2] for q in dev])
    net=Restorer(len(vocab))
    learner=torch.optim.AdamW(net.parameters(),lr=OPT["lr"],weight_decay=OPT["weight_decay"])
    target=OUT/"external.pt";best=float("inf");epoch_best=0;history=[];t=time.monotonic()
    for epoch in range(1,OPT["maximum_epochs"]+1):
        net.train()
        order=rng.permutation(len(blocks))
        losses=0.;nt=0
        for start in range(0,len(order),OPT["batch"]):
            group=[blocks[i] for i in order[start:start+OPT["batch"]]]
            x,labels=batch(trainrows,group)
            result=net(x)
            loss=F.cross_entropy(result.reshape(-1,3),labels.reshape(-1),ignore_index=-100)
            learner.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),OPT["clip"]);learner.step()
            n=sum(q[2] for q in group);losses+=float(loss.detach())*n;nt+=n
        logp=predict_runs(net,dev)
        measures=quality(np.concatenate(logp),y)
        history.append({"epoch":epoch,"train_nll":losses/nt,"external_validation":measures,"seconds":time.monotonic()-t})
        print("external punctuation",epoch,nt,round(losses/nt,4),round(measures["nll"],4),
              [round(v["argmax_f1"],3) for v in measures["classes"]],round(time.monotonic()-t,1),flush=True)
        if measures["nll"]<best-.0001:
            best=measures["nll"];epoch_best=epoch
            tmp=target.with_suffix(".partial");torch.save(net.state_dict(),tmp);tmp.replace(target)
        if epoch-epoch_best>=OPT["patience"]:break
    net.load_state_dict(torch.load(target,map_location="cpu",weights_only=True))
    logp=predict_runs(net,dev)
    byauthor={}
    for a in sorted({q[0].split(".")[0] for q in dev}):
        which=[i for i,q in enumerate(dev) if q[0].split(".")[0]==a]
        byauthor[a]=quality(np.concatenate([logp[i] for i in which]),np.concatenate([dev[i][2] for i in which]))
    traincounts=np.bincount(np.concatenate([q[2] for q in trainrows]),minlength=3)
    prior=np.log(traincounts/traincounts.sum())
    validation=quality(np.concatenate(logp),y)
    record={"plan":digest(PLAN),"corpus":digest(EVIDENCE/"corpus.json"),"vocabulary":digest(OUT/"vocabulary.json"),
        "weights":digest(target),"source_code":digest(Path(__file__).resolve()),"training_class_counts":traincounts.tolist(),
        "external_validation":validation,"per_external_author":byauthor,"selected_epoch":epoch_best,
        "constant_prior_validation_nll":float(-prior[y].mean()),"history":history,"vocabulary_size":len(vocab),
        "parameter_count":sum(p.numel() for p in net.parameters()),"seconds":time.monotonic()-t}
    write(OUT/"training.json",record);write(EVIDENCE/"external_validation.json",record)


def native():
    enc,net=load_model()
    ss=rows(OLD/"hartel.jsonl")
    ptr=np.r_[0,np.cumsum([len(s["words"])-1 for s in ss])]
    value=np.empty((ptr[-1],3),np.float32)
    works=defaultdict(list)
    for i,s in enumerate(ss):works[s["work"]].append(i)
    for work,ids in works.items():
        words=[norm(ss[i]["text"][a:b]) for i in ids for a,b in ss[i]["words"]]
        lp,=predict_runs(net,[(work,enc.encode(words),None)])
        cursor=0
        for i in ids:
            n=int(ptr[i+1]-ptr[i])
            value[ptr[i]:ptr[i+1]]=lp[cursor:cursor+n];cursor+=n+1
        assert cursor==len(words)
    assert np.isfinite(value).all() and np.allclose(np.exp(value).sum(1),1.,atol=4e-6)
    path=STORE/"native_external_scores.npz";tmp=path.with_suffix(".partial.npz")
    np.savez_compressed(tmp,sentence=np.arange(len(ss)),indptr=ptr,logp=value);tmp.replace(path)
    write(STORE/"native_external_scores.json",{"weights":digest(OUT/"external.pt"),"sha256":digest(path),
        "text":digest(OLD/"hartel.jsonl"),"sentences":len(ss),"works":len(works),"internal_gaps":len(value),
        "input":"normalized unpunctuated words concatenated within each work, with historical sentence margins removed after scoring"})
    print("native text only",len(ss),len(value),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser();cli.add_argument("step",choices=("train","native","all"));args=cli.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    with threadpool_limits(1):
        if args.step in ("train","all"):train()
        if args.step in ("native","all"):native()
