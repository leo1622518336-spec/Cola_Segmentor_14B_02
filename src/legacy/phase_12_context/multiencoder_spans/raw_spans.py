"""Apply the structured network to complete plain Latin documents, without a title or work key."""
import argparse
from contextlib import ExitStack
import gc
from pathlib import Path
import pickle
import re
from unittest.mock import patch

from paths_local import DATA,HIST,MODEL,ROOT,read,rows,sha,write
from lattice import coords,decode,posterior
from representations import SOURCES,edges_matrix,words_matrix
from selection import BLEND_WEIGHT,inner_choice,open_scores,score_archive
from train import load_model
import numpy as np
import torch


def enumeration(text):
    forms=set(re.findall(r'\b([IVXLCDM]{1,8})\.(?:\s+|$)',text))
    return {'I','II'}.issubset(forms) and len(forms)>=3


def featurize(text,roman=None,shared=None):
    import encode
    import predict
    from external_intervals import evidence
    from punctuation_adapter import scores
    if roman is None:roman=enumeration(text)
    axis=predict.sentence_axes(text,roman)
    records=[dict(sid=str(i),text=text[a:b],words=w) for i,(a,b,w) in enumerate(axis)]
    if not records:return axis,[]
    plain=[[r['text'][a:b] for a,b in r['words']] for r in records]
    extra=evidence(SOURCES,plain,records);punct=scores(plain)
    forms={predict.form(w) for line in plain for w in line};lex=predict.lexical_readings(forms,predict.vocabulary(forms))
    encoder,tokenizer=encode.load_encoder();pv,attention,wp=encode.extract_work(records,encoder,tokenizer,'cpu')
    del encoder,tokenizer;gc.collect()
    if shared is not None:
        shared.update(phil=(pv,attention,wp),raw={},external=extra,
                      texts=[r['text'] for r in records],plain=plain)
    feature=[]
    for i,r in enumerate(records):
        a,b=wp[i:i+2];lo,hi=a-i,b-i-1;n=len(plain[i]);raw=predict.raw_features(r['text'],r['words'])
        if shared is not None:shared['raw'][r['text'],tuple(map(tuple,r['words']))]=raw
        latin=np.vstack((raw[:1,:768],raw[:,768:1536])) if n>1 else np.zeros((1,768),np.float32)
        q=predict.quantity_features(list(map(predict.form,plain[i])),lex) if n>1 else np.zeros((0,97),np.float32)
        edge=edges_matrix(r,raw[:,1536:],attention[lo:hi],q,predict.counters(plain[i]),{k:extra[k][i] for k in SOURCES},punct[i])
        feature.append((words_matrix(r,latin,pv[a:b]),edge))
    if shared is not None:
        shared['span_inputs']=feature
        predict.frozen_layers.cache_clear();gc.collect()
    return axis,feature


def raw_scores(text,key,epoch,roman=None,*,shared=None):
    axes,features=featurize(text,roman,shared);m=load_model(key,epoch);out=[]
    with torch.inference_mode():
        for (a,b,words),(w,e) in zip(axes,features):
            n=len(words);pw=torch.from_numpy(w.astype(np.float32))[None]
            pe=torch.from_numpy(np.pad(e.astype(np.float32),((1,1),(0,0))))[None]
            energy,_=m(pw,pe,torch.tensor([n]));u=energy.numpy();_,prob=posterior(u,np.array([n]));start,end=coords(n)
            out.append(dict(start=a,end=b,text=text[a:b],words=words,energy=u[0,start,end],posterior=prob[0,start,end]))
    return out


class AdjustedTree:
    def __init__(self,base,learned=None):self.base=base;self.offset=None;self.learned=learned;self.extra=None

    def predict_proba(self,x):
        if self.learned is not None:
            assert self.extra is not None and len(self.extra)==len(x)
            return self.learned.predict_proba(np.column_stack((x,self.extra)))
        p=self.base.predict_proba(x);assert self.offset is not None and len(p)==len(self.offset)
        score=p[:,1]+self.offset
        return np.column_stack((1-score,score))


class Combined:
    def __init__(self,base,neural,center,learner=None):
        self.base=base;self.neural=neural;self.center=center;self.tree=AdjustedTree(base.tree,learner);self.base.tree=self.tree

    def __getattr__(self,name):return getattr(self.base,name)

    def decode(self,sentence,*args,**kwargs):
        item=self.neural[int(sentence['sid'])]
        if self.tree.learned is None:self.tree.offset=BLEND_WEIGHT*(item['posterior']-self.center)
        else:
            from refit import columns
            self.tree.extra=columns(item['energy'],item['posterior'],len(item['words']))
        return self.base.decode(sentence,*args,**kwargs)


def infer(text,fold=None,joint=False,roman=None,*,learned=False,with_scores=False):
    import predict
    roman=enumeration(text) if roman is None else roman
    choice=read(MODEL/'full/choice.json') if fold is None else inner_choice(fold)
    key=''.join(map(str,choice['trained']));shared={} if joint or learned else None
    neural=raw_scores(text,key,choice['epoch'],roman,shared=shared)
    if (joint or learned) and neural:
        import encode
        import external_intervals
        original=predict.get_models
        learner=None;learned_cost=None
        if learned:
            folder=MODEL/'learned_fusion'/('full' if fold is None else f'fold{fold}');lock=read(folder/'choice.json');p=folder/'probability.pkl'
            assert sha(p)==lock['tree_sha256'];learner=pickle.loads(p.read_bytes());learned_cost=lock['cost']
        def with_neural(name,held):
            c,w,f,b=original(name,held)
            if learned_cost is not None:b.cost=learned_cost
            return c,w,f,Combined(b,neural,choice['posterior_center'],learner)
        def precomputed_phil(blocks,*args,**kwargs):
            assert [s['text'] for s in blocks]==shared['texts']
            return shared['phil']
        def precomputed_sources(names,plain,blocks,*args,**kwargs):
            assert plain==shared['plain'] and [s['text'] for s in blocks]==shared['texts']
            return {k:shared['external'][k] for k in names}
        # Both branches use the same public encoders. Reuse only the tensors that
        # this invocation just produced from the user's own text and original offsets.
        with ExitStack() as stack:
            stack.enter_context(patch.object(predict,'get_models',with_neural))
            stack.enter_context(patch.object(predict,'raw_features',lambda s,w:shared['raw'][s,tuple(map(tuple,w))]))
            stack.enter_context(patch.object(encode,'load_encoder',lambda:(None,None)))
            stack.enter_context(patch.object(encode,'extract_work',precomputed_phil))
            stack.enter_context(patch.object(external_intervals,'evidence',precomputed_sources))
            records=list(predict.predictions(text,'witness_boosted',fold,roman))
    else:
        records=[]
        for example in neural:
            s=example['text'];words=example['words'];cuts=decode(example[choice['decoder']]-choice['cost'],len(words));offset=[0,*[words[k][0] for k in cuts],len(s)]
            records.append(dict(start=example['start'],end=example['end'],text=s,words=words,cut_after=cuts,segments=[s[a:b] for a,b in zip(offset,offset[1:])]))
    name='refit_with_multiencoder' if learned else 'witness_plus_multiencoder' if joint else 'multiencoder_spans'
    output=dict(model=name,fold=fold,train=key,epoch=choice['epoch'],sentences=records)
    return (output,neural) if with_scores else output


def replay(work,joint,learned=False):
    axis=rows(HIST/'hartel.jsonl');ids=[i for i,r in enumerate(axis) if r['work']==work];assert ids
    path=ROOT/'data/local/phase_11_cyprian_corpus_mix/works'/work/'body.txt';fold=axis[ids[0]]['fold'];text=path.read_text(encoding='utf-8-sig')
    output,signals=infer(text,fold,joint,learned=learned,with_scores=True);choice=inner_choice(fold);key=''.join(map(str,choice['trained']))
    archive=open_scores(score_archive(key,choice['epoch'],fold));loc={int(i):j for j,i in enumerate(archive['sentence'])}
    folder=(MODEL/'learned_fusion' if learned else MODEL)/f'fold{fold}'
    cutpath=folder/('joint_predictions.npz' if joint else 'predictions.npz');cuts=open_scores(cutpath)
    assert np.array_equal(cuts['sentence'],archive['sentence']) and len(ids)==len(signals)==len(output['sentences'])
    maximum={'energy':0.,'posterior':0.};checks=[]
    for i,signal,s in zip(ids,signals,output['sentences']):
        q=axis[i];j=loc[i];a,b=archive['indptr'][j:j+2];u,v=cuts['indptr'][j:j+2];expected=(np.flatnonzero(cuts['cut'][u:v])+1).tolist()
        assert [list(o) for o in s['words']]==q['words'] and s['text']==q['text'] and (s['start'],s['end'])==(q['start'],q['end'])
        assert s['cut_after']==expected and ''.join(s['segments'])==q['text'],(q['sid'],expected,s['cut_after'])
        for k in maximum:maximum[k]=max(maximum[k],float(np.max(np.abs(signal[k]-archive[k][a:b]))))
        checks.append(dict(sid=q['sid'],arcs=int(b-a),gaps=int(v-u),predicted_cuts=expected))
    dest=folder/(('joint_' if joint else '')+'raw_'+work+'.json')
    write(dest,dict(source=sha(path),cuts_sha256=sha(cutpath),max_abs_arc_error=maximum,all_cuts_identical=True,records=checks,output=output))
    print('raw replay',work,joint,len(ids),maximum,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path);p.add_argument('--output',type=Path);p.add_argument('--fold',type=int,choices=range(4));group=p.add_mutually_exclusive_group();group.add_argument('--joint',action='store_true');group.add_argument('--learned',action='store_true');p.add_argument('--replay');a=p.parse_args()
    if a.replay:replay(a.replay,a.joint,a.learned)
    else:
        if a.input is None or a.output is None:p.error('Supply --input and --output')
        write(a.output,infer(a.input.read_text(encoding='utf-8-sig'),a.fold,a.joint,learned=a.learned))
