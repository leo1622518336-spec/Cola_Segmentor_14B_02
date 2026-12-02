"""Fine-tune a 14B reader to decide a hidden gap from separate left-to-right and right-to-left readings."""
from lora import AttentionAdapter
from reader_words import grammar_marks,words
from qwen_source import source
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

RULE=("A colon is a coherent rhetorical member of a Latin period. Attend to the syntax, parallel "
      "members and cadence of the whole text. A comma can be an editorial aid. Some divisions are unmarked.")


def record(m,row):
    forms=words(row);pieces=[m.tk.encode(" "+w,add_special_tokens=False) for w in forms]
    marks=np.zeros(len(forms)-1,bool);marks[np.asarray(grammar_marks(row),int)-1]=True
    prefix=RULE+"\nLatin period: "+row["text"]+"\n"
    def opening(task):
        content=[dict(role="user",content=prefix+task)]
        return m.tk.apply_chat_template(content,tokenize=True,add_generation_prompt=True,enable_thinking=False)
    return opening("Copy the words in order, marking the end of each colon."),pieces,marks,opening(
                  "Review the words from last to first, marking where each colon begins.")


def sequences(r,d,bar):
    forward,words_,initial,backward=r;n=len(words_)
    assert len(d)==n-1 and all(words_)
    result=[]
    for opening,forms,mask in [(forward,words_,d),(backward,words_[::-1],d[::-1])]:
        seq=list(opening);positions=[];following=[]
        for j,p in enumerate(forms):
            seq.extend(p)
            if j<len(mask):
                positions.append(len(seq)-1);following.append(forms[j+1][0])
                if mask[j]:seq.append(bar)
        result.append((seq,positions,following))
    return result


class Reader(nn.Module):
    def __init__(self):
        super().__init__();self.tk,self.lm,self.dev,_=source();self.lm.requires_grad_(False)
        for block in self.lm.model.layers:
            for name in ("q_proj","v_proj"):
                setattr(block.self_attn,name,AttentionAdapter(getattr(block.self_attn,name)))
        self.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        dim=self.lm.config.hidden_size;self.left=nn.Linear(dim,40).to(self.dev)
        self.right=nn.Linear(dim,40).to(self.dev)
        self.output=nn.Linear(122,1).to(self.dev)
        marker=self.tk.encode(" |",add_special_tokens=False);assert len(marker)==1;self.bar=marker[0]
        self.reset()

    def parameters_to_fit(self):return {k:p for k,p in self.named_parameters() if p.requires_grad}

    def reset(self):
        for m in self.lm.model.modules():
            if isinstance(m,AttentionAdapter):m.reset()
        self.left.reset_parameters();self.right.reset_parameters()
        nn.init.normal_(self.output.weight,std=.015);nn.init.zeros_(self.output.bias)

    def restore(self,path):
        states=torch.load(path,weights_only=True,map_location="cpu");weights=self.parameters_to_fit()
        assert states.keys()==weights.keys()
        with torch.no_grad():
            for key,p in weights.items():p.copy_(states[key])

    def forward(self,samples):
        allseq=[];batches=[[],[]];pos=[[],[]];following=[[],[]];marked=[]
        for r,d in samples:
            pair=sequences(r,d,self.bar);marked.extend(r[2])
            for k,(seq,p,nxt) in enumerate(pair):
                batches[k].extend([len(allseq)]*len(p))
                pos[k].extend(p if k==0 else p[::-1]);following[k].extend(nxt if k==0 else nxt[::-1])
                allseq.append(seq)
        if not marked:return torch.empty(0,device=self.dev)
        maxlen=max(map(len,allseq));tokens=torch.full((len(allseq),maxlen),self.tk.eos_token_id,dtype=torch.long)
        padding=torch.zeros_like(tokens)
        for j,s in enumerate(allseq):tokens[j,:len(s)]=torch.tensor(s);padding[j,:len(s)]=1
        self.lm.model.train(self.training)
        h=self.lm.model(input_ids=tokens.to(self.dev),attention_mask=padding.to(self.dev),use_cache=False).last_hidden_state
        W=self.lm.get_output_embeddings().weight
        x=[];odds=[]
        for k in (0,1):
            state=h[torch.tensor(batches[k],device=self.dev),torch.tensor(pos[k],device=self.dev)].float()
            next_word=torch.tensor(following[k],device=self.dev)
            odds.append((state*(W[self.bar].float()-W[next_word].float())).sum(1))
            norm=F.layer_norm(state,(state.shape[-1],))
            x.append(torch.tanh((self.left if k==0 else self.right)(norm)))
        prior=.22*odds[0]+.08*odds[1]
        printed=torch.tensor(marked,device=self.dev,dtype=torch.float32)
        features=torch.cat((x[0],x[1],x[0]*x[1],printed[:,None],torch.tanh(prior[:,None]/4)),1)
        return prior+self.output(features).squeeze(-1)+1.1*printed

