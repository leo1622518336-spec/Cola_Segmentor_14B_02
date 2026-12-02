"""Register the multi-encoder segmenter's locked sheets and apply its span evidence to raw text."""
import argparse
import pickle
import shutil
import sys
from common import DATA,HERE,MODEL,control_threads,read,save,sha,surfaces
control_threads()
import numpy as np
from coherent_spans import ARCHIVE,PARENT,path,project
from evaluate import recount

BRANCH=MODEL.parent/"phase_12_context/multiencoder_spans"
CODE=HERE.parent/"phase_12_context/multiencoder_spans"
MODES={"neural_spans":"standalone","neural_blend":"fixed","neural_tree":"refit","pooled_paths":"pooled"}
RELATIVE_WEIGHT=.20


def config(root,fold):
    return root/("deployment_choice.json" if fold is None else f"fold{fold}/choice.json")


def pooled(first,second,n):
    denom=1+RELATIVE_WEIGHT
    logp=(np.log(np.maximum(first,1e-10))+RELATIVE_WEIGHT*np.log(np.maximum(second,1e-10)))/denom
    return project(np.minimum(1,np.exp(logp)),n)


def setup(name,fold):
    mode=MODES[name];local=MODEL/name;stage=BRANCH/("full" if fold is None else f"fold{fold}")
    choice=read(stage/"choice.json");key="".join(map(str,choice["trained"]))
    net=BRANCH/("train_"+key)/("epoch_"+str(choice["epoch"])+".pt")
    if not net.exists() and fold is None:return False
    parent=config(MODEL/PARENT,fold)
    spec=dict(mode=mode,parent=PARENT,groups=choice["trained"],epoch=choice["epoch"],center=choice["posterior_center"],
              neural_cost=choice["cost"],neural_decoder=choice["decoder"],relative_weight=RELATIVE_WEIGHT,
              network=net.relative_to(MODEL.parent).as_posix(),network_sha256=sha(net),
              parent_sha256=sha(parent),neural_choice_sha256=sha(stage/"choice.json"))
    if mode=="refit":
        folder=BRANCH/"learned_fusion"/stage.name
        if fold is None and not (folder/"choice.json").exists():return False
        tree=folder/"probability.pkl";lock=read(folder/"choice.json")
        assert sha(tree)==lock["tree_sha256"]
        spec.update(tree=tree.relative_to(MODEL.parent).as_posix(),tree_sha256=sha(tree),cost=lock["cost"])
    save(config(local,fold),spec);save(local/"multiencoder.json",dict(mode=mode,parent=PARENT))
    return True


def register(name):
    mode=MODES[name];axis=surfaces()
    for f in range(4):
        setup(name,f);dest=MODEL/name/f"fold{f}/predictions.npz"
        if mode!="pooled":
            origin=BRANCH/"learned_fusion" if mode=="refit" else BRANCH
            source=origin/f"fold{f}"/("joint_predictions.npz" if mode=="fixed" else "predictions.npz")
            if not dest.is_file() or sha(dest)!=sha(source):
                shutil.copyfile(source,dest)
            continue
        if dest.is_file():continue
        spec=read(config(MODEL/name,f));key="".join(map(str,spec["groups"]))
        old=ARCHIVE/f"fold{f}.npz";lock=read(old.with_suffix(".json"))
        assert sha(old)==lock["arc_sha256"] and lock["all_decodes_identical"]
        new=BRANCH/("train_"+key)/f"scores_{spec['epoch']}_{f}.npz"
        with np.load(old) as a,np.load(new) as b:
            ids,ptr,p=a["sentence"],a["indptr"],a["posterior"]
            assert np.array_equal(ids,b["sentence"]) and np.array_equal(ptr,b["indptr"])
            second=b["posterior"]
        cost=(lock["cost"]+RELATIVE_WEIGHT*spec["center"])/(1+RELATIVE_WEIGHT)
        output=[]
        for i,x,y in zip(ids,ptr,ptr[1:]):
            n=len(axis[i]["words"]);prob=pooled(p[x:y],second[x:y],n)
            cuts=path(prob,n,cost)[0]
            val=np.zeros(n-1,bool);val[np.array(cuts,int)-1]=True;output.append(val)
        np.savez_compressed(dest,sentence=ids,indptr=np.r_[0,np.cumsum(list(map(len,output)))],cut=np.concatenate(output))
        print(name,"fold",f,flush=True)
    setup(name,None)
    s=recount([MODEL/name/f"fold{f}/predictions.npz" for f in range(4)],name)["clean"]
    print(name,s["macro_span_f1"],s["hit"],s["predicted"],flush=True)


def fresh(text,name,fold,roman,post_adjust=None,second_scorer=None):
    from predict import predictions
    if str(CODE) not in sys.path:sys.path.insert(1,str(CODE))
    from raw_spans import raw_scores
    spec=read(config(MODEL/name,fold));key="".join(map(str,spec["groups"]))
    assert sha(MODEL.parent/spec["network"])==spec["network_sha256"]
    parent=spec["parent"]
    assert sha(config(MODEL/parent,fold))==spec["parent_sha256"]
    mode=spec["mode"];cache={} if mode!="standalone" else None
    net=raw_scores(text,key,spec["epoch"],roman,shared=cache)
    if mode=="standalone":
        for row in net:
            length=len(row["words"]);cuts=path(row[spec["neural_decoder"]],length,spec["neural_cost"])[0]
            offsets=[0,*[row["words"][k][0] for k in cuts],len(row["text"])]
            yield dict(start=row["start"],end=row["end"],text=row["text"],words=row["words"],cut_after=cuts,
                       segments=[row["text"][a:b] for a,b in zip(offsets,offsets[1:])])
        return
    if mode=="two_networks":
        from decoder_raw import raw_inputs,score
        from additional_network import extra_columns
        new_weight=MODEL/spec["second"]/("train_"+key)/f"epoch_{spec['second_epoch']}.pt"
        assert sha(new_weight)==spec["second_sha256"]
        rows=[{k:r[k] for k in ("start","end","text","words")} for r in net]
        if "span_inputs" in cache:
            public_inputs=cache["span_inputs"]
        else:
            repeated,public_inputs=raw_inputs(text,roman)
            assert rows==repeated
        scorer=score if second_scorer is None else second_scorer
        added=scorer(rows,public_inputs,spec["second"],key,spec["second_epoch"])
    if mode in ("refit","partition","two_networks"):
        from refit import columns
        tree=MODEL.parent/spec["tree"]
        assert sha(tree)==spec["tree_sha256"]
        learner=pickle.loads(tree.read_bytes())
    def numerical_adjust(s,matrix,p,cost):
        record=net[int(s["sid"])];n=len(s["words"]);neural=record["posterior"]
        if mode in ("refit","partition","two_networks"):
            blocks=[matrix,columns(record["energy"],neural,n)]
            if mode in ("partition","two_networks"):
                from joint_evidence import alternatives
                blocks.append(alternatives(record["energy"],neural,n))
            if mode=="two_networks":
                other=added[int(s["sid"])]
                blocks.append(extra_columns(other["energy"],other["posterior"],n))
            xx=np.column_stack(blocks)
            return learner.predict_proba(xx)[:,1],spec["cost"]
        if mode=="pooled":
            return pooled(p.astype(np.float32),neural.astype(np.float32),n),(cost+RELATIVE_WEIGHT*spec["center"])/(1+RELATIVE_WEIGHT)
        return p+RELATIVE_WEIGHT*(neural-spec["center"]),cost
    def adjust(s,matrix,p,cost):
        values,cutoff=numerical_adjust(s,matrix,p,cost)
        return (values,cutoff) if post_adjust is None else post_adjust(s,values,cutoff)
    yield from predictions(text,parent,fold,roman,prepared=cache,span_adjust=adjust)


if __name__=="__main__":
    cli=argparse.ArgumentParser();cli.add_argument("names",nargs="+",choices=MODES)
    for name in cli.parse_args().names:register(name)
