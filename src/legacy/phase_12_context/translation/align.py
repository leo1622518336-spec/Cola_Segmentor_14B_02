"""Align raw Latin words to a retrieved Wallis work and project only English punctuation."""
from collections import Counter
from functools import lru_cache

from common_trans import AXIS,DATA,HERE,read,rows,sha,write
from retrieval import TranslationBank,raw_words,work_rows
from lexicon import english
import numpy as np

NAMES=['coverage','comma','strong','terminal','unmarked','tight','lexical_confidence','concentration']
FUNCTION={s:e for e,words in {'and':'et atque ac','but':'sed autem at uero','or':'aut uel siue','in':'in','of':'de','from':'ex e a ab','to':'ad','without':'sine','through':'per','before':'ante','after':'post','under':'sub','upon':'super','with':'cum','for':'pro enim nam','not':'non ne','nor':'nec neque','if':'si','that':'quod ut quoniam quia','therefore':'ergo igitur itaque','all':'omnes omnia omnium omnibus','when':'quando cum','as':'sicut tamquam quasi','so':'ita sic','also':'quoque etiam','who':'qui quae quem cui quibus','our':'nostra nostri nostro nostris nostrum','your':'uestri uestra uestro uestris uestrum','be':'est sunt fuit erat esset esse sint sit','my':'mea mei meum','you':'tu uos uobis te tibi','we':'nos nobis','i':'ego me mihi'}.items() for s in words.split()}


def coarse_path(matrix):
    n,m=matrix.shape
    step=(m-1)/max(1,n-1)
    extent=min(m-1,max(7,int(np.ceil(step*4+3))))
    indices=np.arange(m)
    previous=matrix[0]-np.minimum(indices*.004,.7)
    parents=np.zeros((n,m),np.int32)
    for i in range(1,n):
        best=np.full(m,-1e9,np.float32);arg=np.zeros(m,np.int32)
        for delta in range(extent+1):
            arr=previous[:m-delta]-.013*abs(delta-step)
            use=arr>best[delta:];best[delta:][use]=arr[use];arg[delta:][use]=indices[:m-delta][use]
        # Permit omitted passages without assuming that a chapter spans the same words in both editions.
        previous_best=np.maximum.accumulate(previous+.0005*indices)
        starts=np.maximum.accumulate(np.where(previous+.0005*indices>=previous_best,indices,0))
        jump=previous_best-.0005*indices-.22
        use=jump>best;best[use]=jump[use];arg[use]=starts[use]
        parents[i]=arg;previous=matrix[i]+best
    out=np.empty(n,np.int32);out[-1]=int(np.argmax(previous-np.minimum((m-1-indices)*.004,.7)))
    for i in range(n-1,0,-1):out[i-1]=parents[i,out[i]]
    return out


def compatibility(bank,la,en):
    ltypes,lids=np.unique(la,return_inverse=True);etypes,eids=np.unique(en,return_inverse=True)
    inds={str(w):j for j,w in enumerate(etypes)}
    prefixes={}
    for w in inds:
        if len(w)>=5:prefixes.setdefault(w[:5],[]).append(w)
    values=np.zeros((len(ltypes),len(etypes)),np.uint8)
    for i,word in enumerate(ltypes):
        s=str(word);options=dict(bank.lex.senses(s));base=english(s.replace('u','v'))
        for k in (base,s):
            if len(k)>=5:
                for ew in prefixes.get(k[:5],[]):
                    ln=min(len(k),len(ew));common=0
                    while common<ln and k[common]==ew[common]:common+=1
                    if common>=max(5,round(.68*max(len(k),len(ew)))):
                        options[ew]=max(options.get(ew,0.),.95 if k==ew else .79)
        for form,value in options.items():
            if form in inds:
                v=value*(.57 if form in bank.stop else min(1.15,.65+.09*bank.idf[bank.vocab[form]]))
                values[i,inds[form]]=min(255,round(220*v))
        f=FUNCTION.get(s)
        if f in inds:values[i,inds[f]]=max(values[i,inds[f]],131)
    return values,lids,eids


def fine_path(bank,la,en,centers,eng_centers,window=68):
    matrix,li,ei=compatibility(bank,la,en)
    n,m=len(la),len(en)
    xp=np.r_[0,centers+.5,n];yp=np.r_[0,eng_centers+.5,m]
    prior=np.interp(np.arange(n+1),xp,yp).round().astype(int)
    offsets=np.maximum(0,prior-window);upper=np.minimum(m,prior+window)
    trace=np.zeros((n+1,2*window+1),np.uint8)
    previous=-.21*np.arange(upper[0]+1,dtype=np.float32)
    for row in range(1,n+1):
        low,high=offsets[row],upper[row];j=np.arange(low,high+1)
        ix=j-offsets[row-1];pu=previous[np.clip(ix,0,len(previous)-1)]-.32
        pu[(ix<0)|(ix>=len(previous))]=-1e8
        dx=ix-1
        pd=previous[np.clip(dx,0,len(previous)-1)]+matrix[li[row-1],ei[(j-1).clip(0)]]*(2.33/220.)-.72
        pd[(dx<0)|(dx>=len(previous))|(j==0)]=-1e8
        direct=np.maximum(pd,pu);a=np.where(pd>=pu,1,2)
        row_best=np.maximum.accumulate(direct+.21*j)-.21*j
        trace[row,:len(j)]=np.where(row_best>direct+.00001,3,a)
        previous=row_best.astype(np.float32)
    if previous[-1]<-1e7:
        return []
    links=[];i=n;j=m
    while i>0 and j>0:
        k=j-offsets[i]
        if not 0<=k<trace.shape[1]:return []
        direction=trace[i,k]
        if direction==1:
            a=i-1;b=j-1;v=matrix[li[a],ei[b]]/220.
            if v>=.46:links.append((a,b,float(v),bool(en[b] not in bank.stop)))
            i-=1;j-=1
        elif direction==2:i-=1
        elif direction==3:j-=1
        else:return []
    return links[::-1]


def project_gaps(n,marks,links):
    x=np.zeros((max(0,n-1),len(NAMES)),np.float32)
    for (li,ei,ls,lc),(ri,ej,rs,rc) in zip(links,links[1:]):
        dl=ri-li;de=ej-ei
        if dl>9 or de>16 or not (lc or rc):continue
        quality=min(ls,rs,1.)*(.77 if not(lc and rc) else 1.)
        quality/=1.+.095*(dl-1)+.050*(de-1)
        latin_edges=np.arange(li+1,ri+1);where=latin_edges-1
        x[where,0]=quality;x[where,5]=(dl==1)*quality
        x[where,6]=min(ls,rs,1.);x[where,7]=1./dl
        punct=np.flatnonzero(marks[ei:ej])+ei
        if not len(punct):x[where,4]=quality
        for en_index in punct:
            # The gap after the English token en_index lies between two known bilingual content links.
            pos=li+.5+(en_index-ei+.5)*dl/de
            weights=np.exp(-.5*((latin_edges-pos)/(.48+.16*(dl-1)))**2)
            weights/=weights.max()
            k=int(marks[en_index]);x[where,k]=np.maximum(x[where,k],quality*weights)
    return x


class Translator:
    def __init__(self):self.bank=TranslationBank()

    def align(self,items,*,keep_links=False):
        la=raw_words(items);j,info,c,sim=self.bank.match(la)
        bank=self.bank; en=bank.words[j];marks=bank.marks[j]
        links=[]
        if info['available']:
            level=coarse_path(sim);at=bank.centres[j][level]
            links=fine_path(bank,la,en,c,at)
        x=project_gaps(len(la),marks,links)
        counts=Counter();scores={};pos=0
        for i,r in items:
            n=len(r['words']);v=x[pos:pos+n-1].copy();pos+=n;scores[i]=v
            counts.update(gaps=len(v),covered=int(np.count_nonzero(v[:,0])),tight=int(np.count_nonzero(v[:,5])),
                          marks=int(np.count_nonzero(v[:,1:4].max(1)>.10)) if len(v) else 0)
        info.update(english_tokens=len(en),lexical_links=len(links),**counts)
        return (scores,info,links,la,en) if keep_links else (scores,info)


def prepare():
    tr=Translator(); result={};report={}
    for work,items in work_rows().items():
        scores,info,align,la,en=tr.align(items,keep_links=True);result.update(scores)
        # Retain exact source links for independent lexical, punctuation and paragraph review.
        at=DATA/'links';at.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(at/(work+'.npz'),pairs=np.asarray(align,np.float32).reshape(-1,4))
        report[work]=info
        if len(report)%10==0:print('aligned',len(report),flush=True)
    order=sorted(result);assert order==list(range(len(rows())))
    pointer=np.r_[0,np.cumsum([len(result[i]) for i in order])]
    matrix=np.vstack([result[i] for i in order]); assert matrix.shape==(125774,len(NAMES))
    path=DATA/'gap_evidence.npz';np.savez_compressed(path,sentence=order,indptr=pointer,evidence=matrix)
    write(DATA/'alignment.json',dict(works=report,columns=NAMES,shape=matrix.shape,source_sha256=sha(DATA/'english.json'),
          hartel_sha256=sha(AXIS),lexicon_sha256=sha(DATA/'lexicon.json'),aligner_sha256=sha(HERE/'align.py'),evidence_sha256=sha(path)))
    print('total',matrix.shape,'available',int((matrix[:,0]>0).sum()),'tight',int((matrix[:,5]>0).sum()),'marked',int((matrix[:,1:4].max(1)>.10).sum()),flush=True)


if __name__=='__main__':prepare()
