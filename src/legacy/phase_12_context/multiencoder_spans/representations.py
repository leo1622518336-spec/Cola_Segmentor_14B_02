"""Fixed semantic basis built on other texts; label-free archive and identical raw adapter."""
from collections import defaultdict
from functools import lru_cache
import re

from paths_local import AUX,DATA,EXT,HIST,NATIVE,ROOT,read,rows,sha,write
import numpy as np

PC=112
SOURCES=('fell','bezae','wallis')


def normal(text):return ' '.join(re.findall('[a-z]+',text.casefold().replace('v','u').replace('j','i')))


def fit_basis():
    dest=DATA/'semantic_basis.npz'
    if dest.is_file():return
    DATA.mkdir(exist_ok=True,parents=True)
    native={normal(s['text']) for s in rows(HIST/'hartel.jsonl')}
    names=[x['work'] for x in read(AUX/'work_coverage.json') if x['part']==3 and x['edition']['kind']=='independent']
    moments=np.zeros((3,768,768),np.float64);sums=np.zeros((3,768),np.float64);count=0;provenance={}
    for w in names:
        folder=AUX/'works'/w;text=rows(folder/'sentences.jsonl');meta=read(folder/'features.json')
        source=ROOT/meta['original_rows'];phil=EXT/'philberta'/(w+'.npz')
        assert sha(source)==meta['rows_sha256']
        raw=np.load(source,mmap_mode='r');n=np.array([len(r['words']) for r in text]);wp=np.r_[0,np.cumsum(n)];gp=wp-np.arange(len(wp))
        allowed=[i for i,r in enumerate(text) if normal(r['text']) not in native and n[i]>1]
        if not allowed:continue
        vid=np.concatenate([np.arange(wp[i],wp[i+1]-1) for i in allowed]);gid=np.concatenate([np.arange(gp[i],gp[i+1]) for i in allowed]);assert len(vid)==len(gid)
        sel=np.unique(np.linspace(0,len(vid)-1,min(len(vid),1400),dtype=int));count+=len(sel)
        with np.load(phil) as z:
            assert np.array_equal(wp,z['word_ptr']) and z['sid'].tolist()==[s['sentence_id'] for s in text]
            pv=z['vector'][vid[sel]]
        for j,x in enumerate((raw[gid[sel],:768],pv[:,:768],pv[:,768:])):
            y=x.astype(np.float16).astype(np.float32);sums[j]+=y.sum(0,dtype=np.float64);moments[j]+=y.T@y
        provenance[w]={'tokens':len(sel),'unduplicated_sentences':len(allowed),'latin_sha256':meta['rows_sha256'],'phil_sha256':sha(phil)}
    means=(sums/count).astype(np.float32);vectors=[];retained=[]
    for j,cov in enumerate(moments/count):
        cov-=np.outer(means[j],means[j]);value,vec=np.linalg.eigh(cov)
        order=np.argsort(value)[::-1][:PC];axes=vec[:,order];v=value[order]
        signs=np.sign(axes[np.abs(axes).argmax(0),np.arange(PC)]);axes*=signs
        # Partial whitening caps the dominance of common directions without amplifying rare directions excessively.
        scale=np.maximum(v,np.median(v)*.12)**.40;vectors.append((axes/scale).astype(np.float32))
        retained.append(float(v.sum()/np.maximum(value,0).sum()))
    np.savez(dest,means=means,matrices=np.stack(vectors))
    write(DATA/'semantic_basis.json',dict(sha256=sha(dest),training_tokens=count,components=PC,variance_retained=retained,sources=provenance))
    print('semantic basis',count,retained,flush=True)


@lru_cache(maxsize=1)
def basis():
    folder=ROOT/'checkpoints/basis'
    path=folder/'semantic_basis.npz';assert read(folder/'semantic_basis.json')['sha256']==sha(path)
    with np.load(path) as archive:return archive['means'],archive['matrices']


def words_matrix(record,latin,phil):
    mean,transform=basis();channels=(latin,phil[:,:768],phil[:,768:]);parts=[]
    for i,arr in enumerate(channels):
        standardized=(arr.astype(np.float16).astype(np.float32)-mean[i])@transform[i]
        parts.append(np.clip(standardized,-5,5))
    words=[record['text'][a:b] for a,b in record['words']]
    shape=[[min(len(w),20)/10,sum(ch in 'aeiouy' for ch in w.casefold())/4,
            w[:1].isupper(),w[:1].casefold() in 'aeiou',w[-1:].casefold() in 'aeioum',
            w.casefold().endswith(('que','ue','ne')),len(w)<=2] for w in words]
    parts.append(np.asarray(shape,np.float32));return np.column_stack(parts).astype(np.float16)


def edges_matrix(s,syntax,attention,quantity,migne,editions,punct):
    count=len(s['words'])-1;gaps=[s['text'][b:c] for (_,b),(c,_) in zip(s['words'],s['words'][1:])]
    native=np.array([[mark in between for mark in ',;:.!?'] for between in gaps],np.float32).reshape(count,6)
    fell=editions['fell'];bezae=editions['bezae'];en=editions['wallis']
    categor=np.arange(-1,7)
    arrays=(np.clip(syntax,-6,6),np.log1p(20*np.maximum(attention.astype(np.float32),0)),
            np.clip(quantity,-6,6),native*2,(migne[:,None]==categor)*2.,(fell[:,0,None]==categor)*2.,
            np.log1p(np.maximum(fell[:,1:2],0))*.6,np.clip(bezae,-10,2)/3,np.clip(punct,-10,2)/3,en*2)
    return np.column_stack(arrays).astype(np.float16)


def create_cache():
    if (DATA/'features.json').exists():
        try:
            for name in ('word.npy','edge.npy'):np.load(DATA/name,mmap_mode='r')
            return
        except ValueError:
            pass
    fit_basis()
    from external_intervals import evidence
    from punctuation_adapter import archived
    axis=rows(HIST/'hartel.jsonl');external=evidence(SOURCES);punct=archived(len(axis));by=defaultdict(list)
    for i,s in enumerate(axis):by[s['work']].append(i)
    ptr=np.load(NATIVE/'ptr.npy');gp=ptr-np.arange(len(ptr));migne=np.load(EXT/'migne_codes.npy',mmap_mode='r')
    latin=np.load(NATIVE/'bert.npy',mmap_mode='r');syntax=np.load(NATIVE/'syntax.npy',mmap_mode='r')
    wmat=np.lib.format.open_memmap(DATA/'word.npy',mode='w+',dtype=np.float16,shape=(int(ptr[-1]),3*PC+7))
    gmat=None;source_set={}
    for w,indices in by.items():
        quant=np.load(EXT/'quantity'/(w+'.npy'),mmap_mode='r');f=EXT/'philberta'/(w+'.npz')
        with np.load(f) as z:
            ph,att,wp=z['vector'],z['attention'],z['word_ptr'];assert z['sid'].tolist()==[axis[i]['sid'] for i in indices]
        for j,i in enumerate(indices):
            a,b=ptr[i:i+2];lo,hi=gp[i:i+2];x,y=wp[j:j+2];u=x-j;v=y-(j+1)
            assert b-a==y-x==len(axis[i]['words']) and hi-lo==v-u
            wmat[a:b]=words_matrix(axis[i],latin[a:b],ph[x:y])
            other={k:external[k][i] for k in SOURCES}
            g=edges_matrix(axis[i],syntax[a:b-1,:150],att[u:v],quant[u:v],migne[lo:hi],other,punct[i])
            if gmat is None:gmat=np.lib.format.open_memmap(DATA/'edge.npy',mode='w+',dtype=np.float16,shape=(int(gp[-1]),g.shape[1]))
            gmat[lo:hi]=g
        source_set[w]=dict(phil=sha(f),quantity=sha(EXT/'quantity'/(w+'.npy')))
    wmat.flush();gmat.flush();np.save(DATA/'ptr.npy',ptr)
    files={n:sha(DATA/n) for n in ('word.npy','edge.npy','ptr.npy','semantic_basis.npz')}
    write(DATA/'features.json',dict(word_shape=wmat.shape,edge_shape=gmat.shape,files=files,
           hartel=sha(HIST/'hartel.jsonl'),source_set=source_set,latin=sha(NATIVE/'bert.npy'),migne=sha(EXT/'migne_codes.npy'),
           external=list(SOURCES),phil_metadata=read(EXT/'philberta/encoder.json')))
    print('locked features',wmat.shape,gmat.shape,flush=True)


if __name__=='__main__':create_cache()
