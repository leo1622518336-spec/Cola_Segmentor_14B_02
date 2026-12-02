from collections import Counter
from functools import lru_cache

from common_trans import DATA,read,rows,write
from english_text import words_and_marks
from lexicon import Lexicon,STOP,english,latin,lkey
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize


class TranslationBank:
    def __init__(self):
        self.lex=Lexicon()
        self.docs=read(DATA/'english.json')
        self.words=[];self.marks=[];self.centres=[];self.ptr=[0]
        windows=[];whole=[]
        for doc in self.docs:
            words,marks=words_and_marks(doc)
            words=list(map(english,words));self.words.append(words);self.marks.append(np.asarray(marks,np.int8))
            centers=np.unique(np.r_[np.arange(15,len(words),16),max(0,len(words)-1)])
            self.centres.append(centers)
            for j in centers: windows.append(Counter(words[max(0,j-21):min(len(words),j+21)]))
            self.ptr.append(len(windows));whole.append(Counter(words))
        freq=Counter(k for row in windows for k in row)
        self.vocab={w:i for i,w in enumerate(sorted(freq))}
        self.idf=np.asarray([np.log((len(windows)+1)/(freq[w]+1))+1 for w in self.vocab],np.float32)
        self.storage=self.matrix(windows);self.whole=self.matrix(whole)
        self.stop={english(w) for w in STOP}

    def matrix(self,counts):
        ptr=[0];ix=[];val=[]
        for row in counts:
            for w,score in row.items():
                if w in self.vocab and score>0:
                    ix.append(self.vocab[w]);val.append(np.log1p(score)*self.idf[ix[-1]])
            ptr.append(len(ix))
        matrix=csr_matrix((np.array(val,np.float32),ix,ptr),shape=(len(counts),len(self.vocab)))
        return normalize(matrix)

    @lru_cache(130000)
    def translations(self,word):
        return [(w,wgt*wgt*(.10 if w in self.stop else 1.)) for w,wgt in self.lex.senses(word) if w in self.vocab]

    def project(self,words):
        out=Counter()
        for s in words:
            for w,value in self.translations(s):out[w]+=value
        return out

    def match(self,lat):
        n=len(lat)
        centers=np.unique(np.r_[np.arange(13,n,24),max(0,n-1)])
        queries=self.matrix([self.project(lat[max(0,c-15):min(n,c+15)]) for c in centers])
        # Sample by the words alone; short works use each of their windows.
        idx=np.unique(np.rint(np.linspace(0,len(centers)-1,min(65,len(centers)))).astype(int))
        local=(queries[idx]@self.storage.T).toarray()
        best=np.column_stack([local[:,lo:hi].max(1) for lo,hi in zip(self.ptr,self.ptr[1:])])
        docvec=(self.matrix([self.project(lat)])@self.whole.T).toarray()[0]
        votes=(best+1e-6>=best.max(1,keepdims=True)).mean(0)
        scores=.60*best.mean(0)+.24*docvec+.16*votes
        rank=np.argsort(-scores);j=int(rank[0]);second=int(rank[1])
        details=dict(doc=self.docs[j]['id'],second=self.docs[second]['id'],score=float(scores[j]),
                     margin=float(scores[j]-scores[second]),mean_window=float(best[:,j].mean()),
                     vote=float(votes[j]),global_cosine=float(docvec[j]),latin_words=n)
        # A short or unconvincing passage may have no recoverable title in this bank.
        lexical_match=bool(n>=8 and details['margin']>=.022 and details['mean_window']>=.125
                           and (details['vote']>=.14 or details['margin']>=.070))
        # The public contract accepts a complete document. A sermon should not be assigned
        # a book-length florilegium just because the latter contains many matching quotations.
        length_ratio=len(self.words[j])/max(n,1)
        selected=(queries@self.storage[self.ptr[j]:self.ptr[j+1]].T).toarray()
        # Unrelated books of similar length may share the translation's biblical vocabulary.
        # Require that at least half the local semantic matches also respect document order.
        observed=selected.argmax(axis=1)/max(1,selected.shape[1]-1)
        expected=np.linspace(0,1,len(observed))
        ordered_share=float(np.mean(np.abs(expected-observed)<.125))
        details.update(lexical_match=lexical_match,english_per_latin_word=length_ratio,
                       ordered_share=ordered_share,
                       available=bool(lexical_match and .5<=length_ratio<=3.0 and ordered_share>=.5))
        return j,details,centers,selected


def work_rows():
    groups={}
    for i,r in enumerate(rows()):groups.setdefault(r['work'],[]).append((i,r))
    return groups


def raw_words(items):
    return [latin(r['text'][a:b]) for _,r in items for a,b in r['words']]


if __name__=='__main__':
    bank=TranslationBank(); result={}
    for work,items in work_rows().items():
        j,record,*_=bank.match(raw_words(items));d=bank.docs[j]
        result[work]=dict(**record,kind=d['kind'],title=d['title'],oxford=d['oxford_number'])
    write(DATA/'retrieval.json',result)
    candidates=[(w,x) for w,x in result.items() if w.startswith('epistula')]
    print('retrieved',sum(x['available'] for x in result.values()),len(result),'Oxford match',sum(int(w[8:])==x['oxford'] for w,x in candidates),'/',len(candidates),flush=True)
    for w,x in result.items():
        if (not w.startswith('epistula') or int(w[8:])!=x['oxford'] or not x['available']):
            print(w,x['doc'],x['oxford'],round(x['margin'],3),round(x['mean_window'],3),x['available'],flush=True)
