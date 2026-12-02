"""Build the same independent-source interval columns from stored and newly read words."""
from common import DATA, HERE, HISTORY, read, sha
import numpy as np
import sys
from functools import lru_cache


@lru_cache(None)
def bezae_archive():
    path=DATA/"bezae_lines.npz"
    lock=read(path.with_suffix(".json"))
    assert sha(path)==lock["sha256"] and sha(HISTORY/"hartel.jsonl")==lock["text"]
    with np.load(path) as archive:
        ptr=archive["indptr"]
        lp=archive["lp"]
    return [lp[a:b] for a,b in zip(ptr,ptr[1:])]


def fell_rows(sentences):
    if sentences is not None:
        sys.path.insert(1,str(HERE.parent/"phase_12_prosody/editions"))
        from fell_lookup import codes
        return [np.column_stack(codes(words)) for words in sentences]
    path=DATA.parent/"phase_12_prosody/editions/fell1700/native_external_scores.npz"
    lock=read(path.with_suffix(".json"))
    assert sha(path)==lock["sha256"] and sha(HISTORY/"hartel.jsonl")==lock["native_text"]
    with np.load(path) as archive:
        ptr=archive["indptr"]
        assert np.array_equal(archive["sentence"],np.arange(len(ptr)-1))
        values=np.column_stack((archive["code"],archive["support"])).astype(np.int16)
    return [values[a:b] for a,b in zip(ptr,ptr[1:])]


def edition_columns(row, start, end):
    code=np.r_[7,row[:,0],7]
    support=np.r_[24,row[:,1],24]
    marked=(code>=1)&(code<=6)
    strong=marked&(code!=1)
    def within(flag):
        counts=np.r_[0,np.cumsum(flag)]
        return np.minimum(counts[end]-counts[start+1],5)
    return np.column_stack((code[start],code[end],support[start],support[end],
            within(marked),within(strong),within(code<0),within((support>=8)&marked),
            marked[start]&marked[end],(support[start]>=8)&(support[end]>=8))).astype(np.float32)


@lru_cache(None)
def wallis_tools():
    sys.path.insert(1,str(HERE.parent/"phase_12_context/translation"))
    from translation_model import interval,material
    from align import Translator
    return interval,material,Translator


def evidence(sources, sentences=None, blocks=None, key=None):
    columns = {}
    for name in sources:
        if name in ("dualtuned","dualpooled"):
            import dual_editor
            columns[name]=None if sentences is None else dual_editor.fresh(blocks,key,joint=name=="dualpooled")
        elif name in ("mt5tuned","mt5pooled"):
            import mt5_editor
            columns[name]=None if sentences is None else mt5_editor.fresh(blocks,key,joint=name=="mt5pooled")
        elif name == "syntax_reader":
            import syntax_reader
            columns[name]=None if sentences is None else syntax_reader.fresh(blocks,key)
        elif name == "supervised":
            import joint_reader
            columns[name]=None if sentences is None else joint_reader.fresh(blocks,key)
        elif name == "edu":
            if sentences is None:
                from instruct_signals import archive_of
                columns[name]=archive_of("edu_pauses")
            else:
                from edu_pauses import fresh,source
                try:columns[name]=fresh(blocks)
                finally:source.cache_clear()
        elif name == "copy":
            import revision_joint
            columns[name]=None if sentences is None else revision_joint.from_rows(blocks,[int(v) for v in key])
        elif name == "revision":
            import revision_signals
            columns[name] = None if sentences is None else revision_signals.fresh(blocks,key)
        elif name == "instruction":
            import instruct_signals
            columns[name] = instruct_signals.archived() if sentences is None else instruct_signals.fresh(blocks)
        elif name == "restorer":
            import restorer_signals
            columns[name] = restorer_signals.archived() if sentences is None else restorer_signals.fresh(blocks)
        elif name == "prompt":
            import prompt_signals
            columns[name] = None if sentences is None else prompt_signals.fresh(blocks,key)
        elif name == "neighbours":
            import passage_neighbours
            columns[name] = None if sentences is None else passage_neighbours.fresh(blocks,key)
        elif name == "causal":
            import next_word
            columns[name]=next_word.archive() if sentences is None else [next_word.probes(s) for s in sentences]
        elif name == "cadence":
            if sentences is None:
                columns[name]=None
            else:
                import cadence_teacher
                columns[name]=cadence_teacher.from_blocks(*cadence_teacher.trained(key),blocks)
        elif name == "masked":
            import masked_pauses
            columns[name] = masked_pauses.archive() if sentences is None else [masked_pauses.probes(s) for s in sentences]
        elif name == "bezae":
            if sentences is None:
                columns[name] = bezae_archive()
            else:
                import manuscript
                columns[name] = manuscript.from_words(sentences)
        elif name == "fell":
            columns[name] = fell_rows(sentences)
        elif name == "wallis":
            _,material,translator=wallis_tools()
            if sentences is None:
                columns[name]=material()
            elif blocks:
                columns[name],_=translator().align(list(enumerate(blocks)))
            else:
                columns[name]=[]
        else:
            raise ValueError(f"Unknown external interval source: {name}")
    return columns


def add(matrix, evidence_by_source, i, start, end):
    arrays = [matrix]
    for name, rows in evidence_by_source.items():
        if name in ("edu","copy","supervised","syntax_reader","mt5tuned","mt5pooled","dualtuned","dualpooled"):
            from expert_gaps import span
            arrays.append(span(start,end,rows[i]))
        elif name == "revision":
            from revision_signals import interval
            arrays.append(interval(rows[i],start,end))
        elif name == "instruction":
            from instruct_signals import interval
            arrays.append(interval(rows[i],start,end))
        elif name == "restorer":
            from restorer_signals import interval
            arrays.append(interval(rows[i],start,end))
        elif name == "prompt":
            from prompt_signals import interval
            arrays.append(interval(rows[i],start,end))
        elif name == "neighbours":
            from expert_gaps import span
            arrays.append(span(start,end,rows[i]))
        elif name == "causal":
            from next_word import interval
            arrays.append(interval(rows[i],start,end))
        elif name == "cadence":
            from cadence_teacher import interval
            arrays.append(interval(rows[i],start,end))
        elif name in ("bezae","masked"):
            from punctuation_adapter import features
            arrays.append(features(rows[i], start, end))
        elif name == "fell":
            arrays.append(edition_columns(rows[i],start,end))
        elif name == "wallis":
            interval,_,_=wallis_tools()
            arrays.append(interval(rows[i],start,end))
        else:
            raise ValueError(f"Unknown external interval source: {name}")
    return np.column_stack(arrays) if len(arrays) > 1 else matrix
