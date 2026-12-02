"""Apply nested or full-data models to a new UTF-8 Latin text; output original-word coordinates."""
from pathlib import Path
from functools import lru_cache
import argparse
import os
import pickle
import sys
from common import BASE, HERE, MODEL, ROOT, control_threads, read, save, sha
control_threads()
os.environ["HF_HUB_OFFLINE"]="1"
os.environ["TRANSFORMERS_OFFLINE"]="1"
import numpy as np

HIST_PROC=HERE.parent/"phase_11_small_model_colometry"
P1=HERE.parent/"phase_1/trainer"
OLD_PROC=HERE.parent/"phase_11_cyprian_corpus_mix"
sys.path.extend([str(HIST_PROC),str(OLD_PROC),str(P1)])
from prose import sentence_axes
from syntax_layer import StanzaLayer, punctuation
from bert_layer import LatinBertLayer
from linear_heads import design_matrix
from lexical import features as quantity_features, form, lexical_readings, vocabulary
from edition import PunctuationLookup, norm


@lru_cache(None)
def frozen_layers():
    import torch
    torch.set_num_threads(int(os.environ.get("PHASE12_THREADS","1")))
    return StanzaLayer(), LatinBertLayer(), read(ROOT/"checkpoints/phase_3_sequential/M6/config.json")["schema"]


def raw_features(text,axis):
    s, b, schema = frozen_layers()
    words=[dict(word_id=i+1,text=text[a:e],start=a,end=e) for i,(a,e) in enumerate(axis)]
    if len(words)<=1:
        return np.zeros((0,1686))
    par=s.analyze(text,words)
    vectors, alignment=b.encode(text,words)
    gaps=[]
    for j,(units,windows) in enumerate(zip(par["gaps"],alignment["gap_window_ids"])):
        between=text[axis[j][1]:axis[j+1][0]]
        marks=punctuation(between)
        gaps.append(dict(left_word_id=j+1,right_word_id=j+2,has_punctuation=any(marks.values()),
                         between=between,**marks,bert_left_missing=windows[0] is None,
                         bert_right_missing=windows[1] is None,**units))
    return design_matrix(schema,gaps,vectors)


@lru_cache(None)
def publisher():
    return PunctuationLookup(read(ROOT / "data/runtime/migne.json"))


def counters(words):
    tokens=[norm(s) for s in words]
    marks=[]
    for j in range(len(tokens)-1):
        m=publisher().match(tokens,j)
        marks.append(-1 if m is None else (" ,;:.!?".index(m) if m else 0))
    return np.asarray(marks)


@lru_cache(None)
def dependency_parser():
    from grammar import EXT, MODELNAME, Model
    return Model.load(str(EXT/MODELNAME))


def grammar_matrix(sentence, marks, quantity):
    from grammar import D, extract, parse
    from scipy.sparse import csr_matrix
    tree=parse(dependency_parser(),sentence["text"],sentence["words"])
    counts=extract(sentence,tree,marks,quantity)
    data=[];indices=[];ptr=[0]
    for row in counts:
        data.extend(row.values());indices.extend(row);ptr.append(len(data))
    return csr_matrix((np.asarray(data,np.float32),indices,ptr),shape=(len(counts),D+quantity.shape[1]+1))


def get_models(name, fold):
    stage=MODEL/name
    configuration=stage/("deployment_calibration.json" if fold is None else f"fold{fold}/calibration.json")
    structured=stage/("deployment_choice.json" if fold is None else f"fold{fold}/choice.json")
    if configuration.exists():
        cal=read(configuration)
        decoder=None
    elif structured.exists():
        choice=read(structured)
        posterior="weights" in choice and "cost" in choice
        if posterior and "calibration" not in choice:
            boundary=read(MODEL/"lexical_spans"/f"fold{fold}/choice.json")
            assert choice["train"]==boundary["train"]
            choice.update(families=boundary["families"],calibration=boundary["calibration"])
        cal=dict(groups=choice["train"],families=choice["families"],
                 coefficients=choice["calibration"]["w"], intercept=choice["calibration"]["intercept"])
        model_key="".join(map(str,cal["groups"]))
        if posterior:
            from posterior_model import RawPosterior
            decoder=RawPosterior(choice)
        else:
            source=MODEL.parent/"phase_12_prosody"/f"span_{model_key}.pkl"
            if len(model_key)==4:
                source=stage/"span_0123.pkl"
            with source.open("rb") as f:
                decoder=(pickle.load(f),*choice["choice"])
    else:
        raise ValueError(f"No inference configuration for model {name} and fold {fold}")
    if fold is None:
        fitted=MODEL/"matched_full.npy"
    else:
        fitted=BASE/"controls"/("train_"+"".join(map(str,cal["groups"])))/"matched.npy"
    key="".join(map(str,cal["groups"]))
    weights={f:np.load(MODEL/f/("train_"+key)/"weights.npy") for f in cal["families"] if f!="context"}
    return cal,np.load(fitted),weights,decoder


def predictions(text, name, fold, roman=False,*,arc_scores=False,prepared=None,span_adjust=None,external_provider=None):
    raw_device=os.environ.get("PHASE12_RAW_DEVICE","cpu")
    if raw_device not in ("cpu","cuda","auto"):
        raise ValueError("PHASE12_RAW_DEVICE must be cpu, cuda, or auto")
    axes=sentence_axes(text,roman)
    if not axes:
        return
    if all(len(axis)==1 for _,_,axis in axes):
        for a,b,axis in axes:
            yield dict(start=a,end=b,text=text[a:b],words=axis,cut_after=[],segments=[text[a:b]],logit=[])
        return
    if name=="qwen_copy":
        from revision_joint import fresh
        yield from fresh(text,fold,roman)
        return
    if name in ("latin_encoder_reader", "latin_encoder_augment_projection", "latin_encoder_replace_supervised_projection"):
        branch=HERE.parent/"phase_12_context/latin_encoder_reader"
        source=ROOT/"checkpoints/phase_12_context/latin_encoder_reader"
        if name!="latin_encoder_reader":
            family="augment" if name=="latin_encoder_augment_projection" else "replace_supervised"
            source=source/"projection"/family
        part="full" if fold is None else f"fold{fold}"
        origin=read(MODEL/name/"origin.json")
        assert origin["source"]==source.relative_to(ROOT).as_posix()
        assert sha(source/part/"choice.json")==origin["choices"][part]
        assert sha(MODEL/name/part/"choice.json")==origin["choices"][part]
        if str(branch) not in sys.path:
            sys.path.insert(1,str(branch))
        from latin_encoder_raw import fresh
        yield from fresh(text,name,fold,roman,provider=external_provider,device=raw_device)
        return
    if name in ("evidence_readings","tree_readings"):
        from evidence_readings import fresh
        yield from fresh(text,name,fold,roman,provider=external_provider)
        return
    if name=="adjacent_members":
        from adjacent_members import fresh
        yield from fresh(text,fold,roman,provider=external_provider)
        return
    if name=="instruction_readings":
        from instruction_readings import fresh
        yield from fresh(text,fold,roman)
        return
    if name=="judged_readings":
        from judged_readings import fresh
        yield from fresh(text,fold,roman)
        return
    if name=="reading_rerank":
        from reading_rerank import fresh
        yield from fresh(text,fold,roman)
        return
    if name=="counted_revision":
        from counted_risk import fresh
        yield from fresh(text,fold,roman,provider=external_provider)
        return
    if name in ("discut_replace_edu_projection", "discut_replace_supervised_projection", "discut_augment_projection"):
        branch = HERE.parent / "phase_12_context/discut_projection"
        if str(branch) not in sys.path:
            sys.path.insert(1, str(branch))
        from discut_projection_raw import fresh
        yield from fresh(text,name,fold,roman,provider=external_provider,device=raw_device)
        return
    if name in ("revision_projection","discourse_projection","reader_projection",
                "pooled_specialist_projection","pooled_joint_projection",
                "syntax_projection","syntax_joint_projection",
                "joint_reader_projection","full_reader_projection","specialist_projection","specialist_joint_projection",
                "dual_projection","all_editor_projection"):
        from boundary_projection import fresh
        yield from fresh(text,name,fold,roman,provider=external_provider)
        return
    if (MODEL/name/"work_risk.json").is_file() or name=="work_fscore_partition":
        from work_fscore import fresh
        yield from fresh(text,fold,roman)
        return
    if (MODEL/name/"coherence.json").is_file():
        from coherent_spans import fresh
        yield from fresh(text,name,fold,roman)
        return
    if name=="lattice_fusion":
        from lattice_fusion import fresh
        yield from fresh(text,fold,roman,provider=external_provider)
        return
    if name in ("qwen_spans","qwen_adapters","mt5_spans","reader_lattice"):
        from decoder_raw import fresh
        yield from fresh(text,name,fold,roman)
        return
    if (MODEL/name/"multiencoder.json").is_file():
        from neural_fusion import fresh
        yield from fresh(text,name,fold,roman)
        return
    if (MODEL/name/"ensemble.json").is_file():
        from span_vote import apply_text
        yield from apply_text(text,name,fold,roman)
        return
    cal,matched,weights,decoder=get_models(name,fold)
    blocks=[dict(text=text[a:b], words=axis, sid=str(i)) for i,(a,b,axis) in enumerate(axes)]
    docs=[None]*len(blocks)
    if getattr(decoder,"document",False):
        from discourse import descriptions
        docs=descriptions(blocks)
    plain=[[s["text"][a:b] for a,b in s["words"]] for s in blocks]
    from external_intervals import evidence
    source_names=getattr(decoder,"extra_sources",())
    if external_provider is not None:
        additional=external_provider(source_names,plain,blocks,decoder.key)
    elif prepared is not None:
        if plain!=prepared["plain"] or [s["text"] for s in blocks]!=prepared["texts"]:
            raise ValueError("The shared encoder results belong to a different text")
        shared=prepared["external"]
        missing=[k for k in source_names if k not in shared]
        if missing:
            shared={**shared,**evidence(missing,plain,blocks,key=decoder.key)}
        additional={k:shared[k] for k in source_names}
    elif any(s in source_names for s in ("cadence","neighbours","prompt","revision","copy")):
        additional=evidence(source_names,plain,blocks,key=decoder.key)
    else:
        additional=evidence(source_names,plain,blocks)
    punct=[None]*len(blocks)
    if getattr(decoder,"punctuation",False):
        from punctuation_adapter import trained,scores
        trained()
        punct=scores(plain)
    if any(f.removeprefix("aug").startswith("quantity") or f.startswith(("grammar","kernel")) for f in weights):
        forms={form(w) for ws in plain for w in ws}
        lex=lexical_readings(forms,vocabulary(forms))
    phil=None
    if any(f.removeprefix("aug").startswith(("phil","kernel")) for f in weights):
        from encode import extract_work, load_encoder
        from ridge import phil_matrix
        if prepared is None:
            enc,tok=load_encoder()
            pv,links,ptr=extract_work(blocks,enc,tok,"cpu")
        else:
            pv,links,ptr=prepared["phil"]
        phil=phil_matrix(pv,links.astype(np.float32),ptr)
        ph_ptr=ptr-np.arange(len(ptr))
    for i,((a,b,axis),s,words) in enumerate(zip(axes,blocks,plain)):
        if len(words)<=1:
            yield dict(start=a,end=b,text=s["text"],words=axis,cut_after=[],segments=[s["text"]],logit=[])
            continue
        raw=raw_features(s["text"],axis) if prepared is None else prepared["raw"][s["text"],tuple(map(tuple,axis))]
        base=raw@matched[:-1]+matched[-1]
        columns=[base[:,None]]
        marks=None
        quantity=None
        modern=None
        for family in cal["families"]:
            form_type=family.removeprefix("aug")
            if family=="context":
                raise ValueError("Use the context inference adapter for this experiment")
            if (family.endswith("_migne") or family.startswith(("grammar","kernel"))) and marks is None:
                marks=counters(words)
            if (form_type.startswith("quantity") or family.startswith(("grammar","kernel"))) and quantity is None:
                quantity=quantity_features([form(w) for w in words],lex)
            if family.startswith("grammar"):
                columns.append(grammar_matrix(s,marks,quantity) @ weights[family])
                continue
            if form_type.startswith("kernel"):
                from kernel_heads import low_dimensional,response
                x=response(*low_dimensional(raw,phil[ph_ptr[i]:ph_ptr[i+1]],quantity,marks))
            elif form_type.startswith("lamb"):
                from lamb_transfer import encode_one
                modern=encode_one(s["text"],axis)
                x=np.column_stack((modern,raw[:,1536:]))
            elif form_type.startswith("phil"):
                x=np.column_stack((phil[ph_ptr[i]:ph_ptr[i+1]],raw[:,1536:]))
            else:
                x=raw
            if form_type.startswith("quantity"):
                x=np.column_stack((x,quantity))
            if family.endswith("_migne"):
                x=np.column_stack((x,*[(marks==k)*4 for k in range(-1,7)]))
            x=np.column_stack((x,np.ones(len(x),np.float32))).astype(np.float32)
            columns.append(x @ weights[family].astype(np.float32))
        matrix=np.column_stack(columns)
        z=matrix@np.asarray(cal["coefficients"])+cal["intercept"]
        if getattr(decoder,"edition_calibration",False):
            import edition_consensus
            source=edition_consensus.columns(s,marks,additional["fell"][i],additional["bezae"][i],punct[i])
            calibration=edition_consensus.stored(decoder.key,tuple(cal["families"]))
            z=edition_consensus.transform(matrix,source,calibration)
        details={}
        if hasattr(decoder,"decode"):
            expert=None
            extra_args={}
            if getattr(decoder,"ordered",False):
                import ordered_gaps
                from syntax import parse
                assert tuple(cal["families"])==ordered_gaps.FAMILIES
                numeric,categorical=ordered_gaps.sentence_features(s,parse(dependency_parser(),s["text"],axis),
                    raw,phil[ph_ptr[i]:ph_ptr[i+1]],modern,quantity,marks,additional["fell"][i],additional["bezae"][i],punct[i])
                logits=ordered_gaps.predict_new(decoder.key,matrix,numeric,categorical)
                z=(1-ordered_gaps.MIX)*z+ordered_gaps.MIX*logits[:,-1]
                extra_args["ordered_logits"]=logits
            if decoder.experts:
                from expert_gaps import score
                expert=score(matrix,decoder.experts,cal["families"])
            if arc_scores:
                extra_args["return_scores"]=True
            if span_adjust is not None:
                extra_args["span_adjust"]=span_adjust
            cuts=decoder.decode(s,z,raw,quantity,marks,dependency_parser(),docs[i],punct[i],expert,additional,i,**extra_args)
            if arc_scores:
                cuts,details["_arc"]=cuts
        elif decoder is not None:
            sys.path.insert(0,str(HERE.parent/"phase_12_prosody"))
            from spans import decode
            cuts=decode(s["text"],axis,z,*decoder)
            sys.path.pop(0)
        else:
            cuts=(np.flatnonzero(z>cal["threshold"])+1).tolist()
        offsets=[0,*[axis[k][0] for k in cuts],len(s["text"])]
        yield dict(start=a,end=b,text=s["text"],words=axis,cut_after=cuts,logit=z.tolist(),
                   segments=[s["text"][u:v] for u,v in zip(offsets,offsets[1:])],**details)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("input",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--model",default=None)
    p.add_argument("--fold",type=int,choices=range(4))
    p.add_argument("--roman-ordinals",action="store_true")
    args=p.parse_args()
    if args.model is None:
        args.model=read(MODEL/"selected.json")["model"]
    text=args.input.read_text(encoding="utf-8-sig")
    records=list(predictions(text,args.model,args.fold,args.roman_ordinals))
    save(args.output,dict(model=args.model,fold=args.fold,sentences=records))
    print(len(records), "sentences;",sum(len(r["segments"]) for r in records),"segments")
