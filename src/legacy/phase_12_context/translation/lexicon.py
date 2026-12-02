from collections import Counter,defaultdict
from functools import lru_cache
import re
import unicodedata

from common_trans import DATA,ROOT,SOURCE,read,rows,write
from english_text import ENWORD
import numpy as np
from scipy.sparse import csr_matrix

STOP=set('a an the and or but of to in by for with from on at as i you he she it we they me him us them my your his her our their this that these those be have do so than if not no who which what also all any yet already one very more most one other same own thing such etc abb esp used usually gen act pass fig lit kind name able often make person someone something somethinglike'.split())
IRREGULAR={'is':'be','are':'be','was':'be','were':'be','been':'be','art':'be','hast':'have','hath':'have','has':'have','had':'have','dost':'do','doth':'do','does':'do','did':'do','done':'do','said':'say','saith':'say','spake':'speak','spoke':'speak','spoken':'speak','seen':'see','saw':'see','came':'come','gone':'go','went':'go','gave':'give','given':'give','made':'make','men':'man','women':'woman','brethren':'brother','children':'child','thee':'you','thou':'you','ye':'you','thy':'your','thine':'your','unto':'to','ourselves':'we','himself':'he','themselves':'they','ours':'our','whom':'who','whose':'who','cannot':'cannot','better':'good','best':'good','death':'death'}
ENDINGS=sorted(set('ibus arum orum erum erunt isset issent isse eris ebit ebunt bant batur buntur mur mini ntur atur etur itur antur entur iuntur amus emus imus atis etis itis anti enti antes entes antur andum endum anda enda ium ae am as is os um us em es en ia io ius aim ant ent unt it at et unt te re ri eris erem ere are ire ens ans i a e o u m s'.split()),key=lambda s:(-len(s),s))
LA_STOP=set('a ab ac ad at aut autem an ante apud cum cur de dico dum e et enim ergo est ex iam in inter ita ne nec neque non nunc per pro qua quam quasi que quem quia quicumque quidem quid quis quo quod quoniam quos se sed si sic sine sub tam tamen tunc uel uero ut'.split())
FORMS={s:k for k,forms in {'deus':'deus dei deo deum deos dii deorum deis','dominus':'dominus domine domini dominos dominum dominis dominorum domino','christus':'christus christe christi christum christo','sum':'sum es est sunt sumus estis erat erant esse fuit fuerunt fuerit','qui':'qui quae quod quam quos quibus quem cui cuius quorum quarum','ille':'ille illa illud illum illi illius illis illam illorum','nos':'nos nobis nostrum nostros nostras nostra nostris','ego':'ego me mihi','uos':'uos uobis','tu':'tu tibi te','is':'eius eum eam eorum eis ea eos','frater':'frater fratres fratrem fratrum fratri fratribus','ecclesia':'ecclesia ecclesiae ecclesiam ecclesiis ecclesiarum','domus':'domus domum domo'} .items() for s in forms.split()}


@lru_cache(140000)
def latin(word):
    s=word.casefold().replace('æ','ae').replace('œ','oe').replace('v','u').replace('j','i')
    return ''.join(c for c in unicodedata.normalize('NFKD',s) if c.isalpha())


@lru_cache(100000)
def lkey(s):
    s=latin(s)
    if s in FORMS:return FORMS[s]
    if s in LA_STOP or len(s)<=3:return s
    for ending in ENDINGS:
        if s.endswith(ending) and len(s)-len(ending)>=3:
            return s[:-len(ending)]
    return s


@lru_cache(100000)
def english(s):
    s=s.casefold().replace('’',"'")
    if s.endswith("'s"):s=s[:-2]
    if s in IRREGULAR:return IRREGULAR[s]
    if s.endswith('ies') and len(s)>4:return s[:-3]+'y'
    if s.endswith('ing') and len(s)>6:s=s[:-3]
    elif s.endswith('ed') and len(s)>5:s=s[:-2]
    elif s.endswith('eth') and len(s)>5:s=s[:-3]
    elif s.endswith('s') and len(s)>4 and not s.endswith(('ss','us','is')):s=s[:-1]
    if len(s)>4 and s[-1]==s[-2] and s[-1] in 'dtpng':s=s[:-1]
    if len(s)>4 and s.endswith('e'):s=s[:-1]
    return s


def bib_index(book):
    return {c['chapter']:{v['verse']:v['text'] for v in c['verses']} for c in book['chapters']}


def sparse_docs(docs):
    voc=sorted(set().union(*docs))
    index={s:i for i,s in enumerate(voc)}
    ptr=[0];ids=[]
    for row in docs:
        ids.extend(sorted(index[s] for s in row));ptr.append(len(ids))
    x=csr_matrix((np.ones(len(ids),dtype=np.int32),ids,ptr),shape=(len(docs),len(voc)))
    return voc,x


def prepare():
    verses={}
    for key in ('vulgate','kjv'):
        verses[key]={book['name']:bib_index(book) for book in read(SOURCE/(key+'.json'))['books']}
    reserved=set()
    for r in rows():
        ws=[latin(r['text'][a:b]) for a,b in r['words']]
        reserved.update(tuple(ws[j:j+8]) for j in range(len(ws)-7))
    ls=[];es=[];excluded=0
    for book,b in verses['vulgate'].items():
        if book not in verses['kjv'] or book in ('Psalms','Esther','Daniel'):continue
        for chapter,v in b.items():
            e=verses['kjv'][book].get(chapter,{})
            if set(v)!=set(e):continue
            for i in sorted(v):
                la=[latin(s) for s in ENWORD.findall(re.sub(r'<[^>]+>',' ',v[i]))]
                en=[english(s) for s in ENWORD.findall(re.sub(r'<[^>]+>',' ',e[i]))]
                if any(tuple(la[j:j+8]) in reserved for j in range(len(la)-7)):
                    excluded+=1;continue
                if 3<=len(la)<=100 and 3<=len(en)<=140:
                    ls.append(set(map(lkey,la)));es.append(set(en))
    la,A=sparse_docs(ls);en,B=sparse_docs(es)
    n=len(ls);fa=np.asarray(A.sum(axis=0)).ravel();fb=np.asarray(B.sum(axis=0)).ravel()
    co=(A.T@B).tocsr(); translations={}
    for i,word in enumerate(la):
        lo,hi=co.indptr[i:i+2]; ids=co.indices[lo:hi];c=co.data[lo:hi].astype(float)
        if fa[i]<2:continue
        weighted=c/np.sqrt(fa[i]*fb[ids]) * c/(c+2.) * np.clip(np.log((c*n+1)/(fa[i]*fb[ids]+1)),0,5)**.35
        pos=np.argsort(-weighted)[:16]
        opts={en[ids[j]]:round(float(min(1.,3.1*weighted[j])),4) for j in pos if c[j]>=2 and weighted[j]>.035}
        if opts:translations[word]=opts
    gloss=defaultdict(dict)
    for line in (SOURCE/'DICTLINE.GEN').read_bytes().decode('latin1').splitlines():
        if len(line)<111:continue
        roots={latin(line[k:k+19].strip()) for k in (0,19,38,57)}-{'','zzz'}
        raw=line[110:].partition('[')[0]
        raw=re.sub(r'\([^)]*\)',' ',raw)
        chunks=re.split('[;,]',raw)
        for j,chunk in enumerate(chunks[:7]):
            strength=.87 if j==0 else .73 if j<=2 else .49
            for w in (english(s) for s in ENWORD.findall(chunk)):
                if len(w)<3 or w in STOP:continue
                for stem in roots:gloss[stem][w]=max(strength,gloss[stem].get(w,0.))
    write(DATA/'lexicon.json',dict(verses=n,removed_shared_eight_words=excluded,bible=translations,gloss=gloss))
    print('lexicon',n,excluded,len(translations),len(gloss),flush=True)


class Lexicon:
    def __init__(self):
        obj=read(ROOT/'data/runtime/wallis_lexicon.json');self.bible=obj['bible'];self.gloss=obj['gloss']

    @lru_cache(120000)
    def senses(self,word):
        s=latin(word); stem=lkey(s)
        out=dict(self.bible.get(stem,{}))
        roots=[s,stem]
        roots.extend(s[:-len(e)] for e in ENDINGS if s.endswith(e) and len(s)-len(e)>=2)
        for r in dict.fromkeys(roots):
            if r in self.gloss:
                for w,v in self.gloss[r].items():out[w]=max(out.get(w,0.),v*(1. if r in (s,stem) else .81))
                if len(r)>=3:break
        # Orthographic resemblance is especially informative for personal names and theological vocabulary.
        if len(s)>4:out[english(s.replace('u','v'))]=max(out.get(english(s.replace('u','v')),0.),.69)
        return tuple(sorted(out.items(),key=lambda v:(-v[1],v[0]))[:28])


if __name__=='__main__':prepare()
