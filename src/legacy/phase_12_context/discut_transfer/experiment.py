"""Resource-bounded supervised DiscUT transfer with actual nested work-group fits."""
import argparse
from collections import defaultdict
import gc
from itertools import combinations
import time
import sys
from paths_discut import CACHE, HERE, HISTORY, MODEL, REPORT, ROOT, SOURCE, protocol, read, rows, save, sha, source_lock
from data_discut import Corpus, batches, prepare
from model_discut import Suffix, amp, configure, full_model, prefix_model
import numpy as np
import torch

KEYS = [''.join(map(str, x)) for n in (2, 3) for x in combinations(range(4), n)]


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.partial.pt')
    torch.save(value, tmp)
    tmp.replace(path)


def canonical(ids, device):
    width = ((len(ids) + 31) // 32) * 32
    x = torch.full((1, width), 1, dtype=torch.long, device=device)
    mask = torch.zeros((1, width), dtype=torch.bool, device=device)
    x[0, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
    mask[0, :len(ids)] = True
    return x, mask


def equivalence(device):
    tokens = prepare()
    corpus = Corpus()
    candidates, _, _, _ = corpus.training('01', False)
    selected = [candidates[0], max(candidates, key=lambda i: len(corpus.windows[i]['ids']))]
    full = full_model().to(device)
    original = []
    with torch.inference_mode():
        for i in selected:
            ids, mask = canonical(corpus.windows[i]['ids'], device)
            result = full(ids, attention_mask=mask, output_hidden_states=True)
            original.append((result.hidden_states[21].clone(), result.logits.clone()))
    prefix = full.roberta
    prefix.encoder.layer = torch.nn.ModuleList(list(prefix.encoder.layer[:21]))
    full.classifier = torch.nn.Identity()
    checks = []
    with torch.inference_mode():
        for variant in protocol()['variants']:
            suffix = Suffix(variant).to(device).eval()
            for j, i in enumerate(selected):
                ids, mask = canonical(corpus.windows[i]['ids'], device)
                hidden = prefix(ids, attention_mask=mask).last_hidden_state
                length = len(corpus.windows[i]['ids'])
                pad = hidden.clone()
                pad[:, length:] = 0.
                actual = suffix(pad, mask)
                a = float((hidden[:, :length] - original[j][0][:, :length]).abs().max())
                b = float((actual[:, :length] - original[j][1][:, :length]).abs().max())
                assert a == 0. and b <= 1e-6, (variant, i, a, b)
                checks.append(dict(variant=variant, window=i, length=length, batch_shape=list(ids.shape),
                                   prefix_max_abs=a, logits_max_abs=b))
            del suffix
    del full, prefix, original
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    save(REPORT / 'source_equivalence.json', dict(device=str(device), torch=torch.__version__, checks=checks,
         source_sha256=sha(SOURCE / 'source.json'), source_weights_sha256=protocol()['source_weights_sha256'],
         preserves_original_classifier=True, all_checks_passed=True))
    print('DiscUT source equivalence passed', str(device), flush=True)


def cache_signature(device):
    return dict(tokenization_sha256=sha(MODEL / 'tokenization.json'), source_sha256=sha(SOURCE / 'source.json'),
                torch=torch.__version__, cuda=torch.version.cuda, device=str(device),
                device_name=torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu',
                dtype='float32', prefix_layers=21, canonical_batch='one window padded to multiple of32')


def cache(device):
    tokens = prepare()
    signature = cache_signature(device)
    target = CACHE / 'cache.json'
    if target.exists():
        assert read(target)['signature'] == signature
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    model = prefix_model().to(device)
    windows = tokens['windows']
    lookup = [None] * len(windows)
    chunks = []
    tick = time.monotonic()
    with torch.inference_mode():
        for number, begin in enumerate(range(0, len(windows), 128)):
            final = min(begin + 128, len(windows))
            file = CACHE / f'chunk_{number:04}.npy'
            marker = file.with_suffix('.json')
            if marker.exists():
                meta = read(marker)
                assert meta['signature'] == signature and sha(file) == meta['sha256']
            else:
                values, ptr = [], [0]
                for i in range(begin, final):
                    tokens_i = windows[i]['ids']
                    ids, mask = canonical(tokens_i, device)
                    hidden = model(ids, attention_mask=mask).last_hidden_state[0, :len(tokens_i)]
                    values.append(hidden.cpu().numpy().copy())
                    ptr.append(ptr[-1] + len(tokens_i))
                array = np.concatenate(values)
                tmp = file.with_suffix('.partial.npy')
                with tmp.open('wb') as stream:
                    np.save(stream, array, allow_pickle=False)
                tmp.replace(file)
                meta = dict(signature=signature, begin=begin, end=final, indptr=ptr,
                            shape=list(array.shape), sha256=sha(file))
                save(marker, meta)
            for i, lo, hi in zip(range(begin, final), meta['indptr'], meta['indptr'][1:]):
                lookup[i] = [number, lo, hi]
            chunks.append(dict(file=file.name, sha256=meta['sha256'], windows=final-begin))
            print('DiscUT prefix', final, '/', len(windows), 'seconds', round(time.monotonic()-tick, 1), flush=True)
    assert all(item is not None for item in lookup)
    save(target, dict(signature=signature, lookup=lookup, chunks=chunks))
    del model
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()


def loss_for(logits, labels, work_weights, positive):
    observed = labels >= 0
    target = labels.clamp(min=0)
    losses = torch.nn.functional.cross_entropy(logits.float().transpose(1, 2), target, reduction='none')
    weight = work_weights * observed * torch.where(target == 1, positive, 1.)
    return (losses * weight).sum() / weight.sum().clamp(min=1)


def pilot(device):
    equivalence(device)
    cache(device)
    corpus = Corpus()
    evidence = []
    for variant, variant_cfg in protocol()['variants'].items():
        torch.manual_seed(protocol()['training']['seed'])
        model = Suffix(variant).to(device)
        ids, weights, positive, scope = corpus.training('01', variant_cfg['balanced'])
        chosen = batches(corpus.windows, ids)[:2]
        optimizer = torch.optim.AdamW(model.trainable().values(), lr=.0001)
        initial = model.checkpoint()
        losses = []
        for batch in chosen:
            h, mask, y, w = (v.to(device) for v in corpus.bundle(batch, weights))
            model.train()
            optimizer.zero_grad(set_to_none=True)
            with amp(device):
                logits = model(h, mask)
                loss = loss_for(logits, y, w, positive)
            gradient = torch.autograd.grad(loss, logits, retain_graph=True)[0]
            assert int(torch.count_nonzero(gradient[y < 0])) == 0
            known = y >= 0
            manual = torch.nn.functional.cross_entropy(logits.float()[known], y[known], reduction='none')
            ew = w.expand_as(y)[known] * torch.where(y[known] == 1, positive, 1.)
            torch.testing.assert_close(loss, (manual * ew).sum()/ew.sum(), rtol=1e-5, atol=1e-6)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.trainable().values(), 1.)
            optimizer.step()
            losses.append(float(loss))
        current = model.checkpoint()
        changed = {name: int(torch.count_nonzero(current[name]-initial[name])) for name in current}
        assert changed['classifier.weight'] > 0 and any(v > 0 for k, v in changed.items() if 'lora_b' in k)
        maximum = torch.cuda.max_memory_allocated() / 1024**3 if device.type == 'cuda' else None
        assert maximum is None or maximum < 12.
        evidence.append(dict(variant=variant, losses=losses, unknown_gradient_zero=True,
                             known_label_loss_equivalent=True, parameter_changes=changed, peak_gpu_gib=maximum,
                             trainable_parameters=sum(p.numel() for p in model.trainable().values())))
        del model, optimizer, initial, current
        gc.collect()
    save(REPORT / 'pilot.json', dict(source_equivalence_sha256=sha(REPORT/'source_equivalence.json'),
        protocol_sha256=sha(HERE/'protocol.json'), cache_signature=corpus.cache_meta['signature'],
        training_key='01', evidence=evidence, passed=True))
    print('DiscUT pilot passed all four configurations', flush=True)


def fit(corpus, key, variant, device, stop_epoch=None):
    cfg = protocol()['training']
    stop_epoch = cfg['epochs'] if stop_epoch is None else stop_epoch
    folder = MODEL / variant / ('train_' + key)
    folder.mkdir(parents=True, exist_ok=True)
    idx, weights, positive, scope = corpus.training(key, protocol()['variants'][variant]['balanced'])
    scope.update(axis_sha256=sha(HISTORY/'hartel.jsonl'), answers_sha256=sha(HISTORY/'answers.jsonl'),
                 source_sha256=sha(SOURCE/'source.json'), tokenization_sha256=sha(MODEL/'tokenization.json'),
                 protocol_sha256=sha(HERE/'protocol.json'), variant=variant, seed=cfg['seed'])
    scope_file = folder / 'scope.json'
    if scope_file.exists():
        assert read(scope_file) == scope
    else:
        save(scope_file, scope)
    complete = max([0] + [e for e in range(1, stop_epoch+1) if (folder/f'epoch_{e}.json').exists()])
    if complete >= stop_epoch:
        return
    torch.manual_seed(cfg['seed'])
    model = Suffix(variant).to(device)
    trainable = model.trainable()
    optimizer = torch.optim.AdamW([
        {'params': [p for k, p in trainable.items() if 'classifier' not in k], 'base_lr': cfg['adapter_lr']},
        {'params': list(model.classifier.parameters()), 'base_lr': cfg['classifier_lr']}],
        weight_decay=cfg['weight_decay'])
    if complete:
        file = folder / f'resume_{complete}.pt'
        assert sha(file) == read(folder/f'epoch_{complete}.json')['resume_sha256']
        state = torch.load(file, map_location='cpu', weights_only=True)
        model.restore(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        del state
    initial = model.checkpoint()
    for epoch in range(complete+1, stop_epoch+1):
        torch.manual_seed(cfg['seed'] + epoch)
        rng = np.random.default_rng(cfg['seed'] + epoch)
        model.train()
        factor = 1. if epoch <= 3 else cfg['lr_factor_after_epoch3']
        for group in optimizer.param_groups:
            group['lr'] = group['base_lr'] * factor
        tick, losses = time.monotonic(), []
        for batch in batches(corpus.windows, idx, rng):
            h, mask, y, w = (v.to(device) for v in corpus.bundle(batch, weights))
            optimizer.zero_grad(set_to_none=True)
            with amp(device):
                loss = loss_for(model(h, mask), y, w, positive)
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable.values(), cfg['clip_norm'])
            optimizer.step()
            losses.append(float(loss.detach()))
        checkpoint = model.checkpoint()
        resume = folder / f'resume_{epoch}.pt'
        atomic(resume, dict(model=checkpoint, optimizer=optimizer.state_dict(), epoch=epoch))
        weight_sha = None
        if epoch in cfg['saved_epochs'] or epoch == stop_epoch:
            file = folder / f'epoch_{epoch}.pt'
            atomic(file, checkpoint)
            weight_sha = sha(file)
        changes = {k: int(torch.count_nonzero(checkpoint[k] - initial[k])) for k in checkpoint}
        assert changes['classifier.weight'] > 0
        peak = torch.cuda.max_memory_allocated()/1024**3 if device.type == 'cuda' else None
        assert peak is None or peak < 12.
        save(folder/f'epoch_{epoch}.json', dict(train=key, variant=variant, epoch=epoch,
            weights_sha256=weight_sha, resume_sha256=sha(resume), scope_sha256=sha(scope_file),
            mean_loss=float(np.mean(losses)), batches=len(losses), seconds=time.monotonic()-tick,
            trainable_parameters=sum(p.numel() for p in trainable.values()), parameter_changes=changes,
            device=str(device), training_precision='bfloat16' if device.type=='cuda' else 'float32', peak_gpu_gib=peak))
        old = folder / f'resume_{epoch-1}.pt'
        if old.exists():
            old.unlink()
        print('DiscUT fit', variant, key, epoch, 'loss', round(float(np.mean(losses)),5), 'GiB', peak, flush=True)
    del model, optimizer, initial
    gc.collect()


def load(variant, key, epoch, device):
    folder = MODEL / variant / ('train_' + key)
    file = folder / f'epoch_{epoch}.pt'
    assert sha(file) == read(folder/f'epoch_{epoch}.json')['weights_sha256']
    model = Suffix(variant)
    model.restore(torch.load(file, map_location='cpu', weights_only=True))
    return model.to(device).eval()


def window_logits(model, hidden, ids, device):
    _, mask = canonical(ids, device)
    values = torch.zeros((1, mask.shape[1], 1024), dtype=torch.float32, device=device)
    values[0, :len(ids)] = torch.as_tensor(np.array(hidden), device=device)
    logits = model(values, mask)[0, :len(ids)].float()
    return (logits[:,1]-logits[:,0]).cpu().numpy()


def export(corpus, variant, key, epoch, held, device):
    assert str(held) not in key
    folder = MODEL / variant / ('train_'+key)
    file = folder / f'scores_{epoch}_{held}.npz'
    marker = file.with_suffix('.json')
    if marker.exists():
        assert sha(file) == read(marker)['sha256']
        return
    model = load(variant, key, epoch, device)
    ids = [i for i,s in enumerate(corpus.axis) if s['fold']==held]
    output=[]
    with torch.inference_mode():
        for sid in ids:
            rec = corpus.records[sid]
            windows = []
            for j, tokens in enumerate(rec['ids']):
                i = rec['window_start']+j
                windows.append(window_logits(model, corpus.hidden(i), tokens, device))
            output.append(np.array([windows[w][at] for w,at in rec['mapping'][1:]],np.float32))
    tmp=file.with_suffix('.partial.npz')
    np.savez_compressed(tmp,sentence=ids,indptr=np.r_[0,np.cumsum(list(map(len,output)))],logit=np.concatenate(output))
    tmp.replace(file)
    save(marker,dict(train=key,variant=variant,held=held,epoch=epoch,sha256=sha(file),
         weight_sha256=sha(folder/f'epoch_{epoch}.pt'),axis_sha256=sha(HISTORY/'hartel.jsonl'),
         cache_signature=corpus.cache_meta['signature'],inference_precision='float32'))
    del model
    gc.collect()
    print('DiscUT export',variant,key,epoch,held,flush=True)


def coords(n):
    end,start=np.tril_indices(n)
    return start,end+1


def decode(logits,mode,cost):
    if mode=='gap':
        return (np.flatnonzero(logits>cost)+1).tolist()
    n=len(logits)+1
    p=1/(1+np.exp(-np.clip(logits.astype(np.float64),-35,35)))
    ends=np.r_[1.,p,1.]
    joined=np.r_[0.,np.log1p(-p),0.]
    cumulative=np.r_[0.,np.cumsum(joined)]
    a,b=coords(n)
    probability=ends[a]*ends[b]*np.exp(cumulative[b]-cumulative[a+1])
    best=np.zeros(n+1);back=np.zeros(n+1,int);cursor=0
    for end in range(1,n+1):
        trial=best[:end]+probability[cursor:cursor+end]-cost
        back[end]=int(trial.argmax());best[end]=trial[back[end]];cursor+=end
    cuts=[];end=n
    while back[end]>0:
        end=int(back[end]);cuts.append(end)
    return cuts[::-1]


def options():
    return [('gap',v) for v in protocol()['gap_logit_thresholds']]+[('span',v) for v in protocol()['span_marginal_costs']]


def archive(variant,key,epoch,held):
    return MODEL/variant/('train_'+key)/f'scores_{epoch}_{held}.npz'


def select(fold):
    target=MODEL/f'fold{fold}/choice.json'
    if target.exists():
        return read(target)
    axis,answers=rows(HISTORY/'hartel.jsonl'),rows(HISTORY/'answers.jsonl')
    groups=sorted(set(range(4))-{fold});curve=[];settings=[];receipts={}
    for variant in protocol()['variants']:
        for epoch in protocol()['training']['saved_epochs']:
            counts=defaultdict(lambda:np.zeros((len(options()),3),np.int64))
            for held in groups:
                key=''.join(str(g) for g in groups if g!=held)
                file=archive(variant,key,epoch,held);meta=read(file.with_suffix('.json'))
                assert meta['train']==key and meta['held']==held and sha(file)==meta['sha256']
                receipts[str(file.relative_to(MODEL))]=sha(file)
                with np.load(file,allow_pickle=False) as z:
                    for sid,lo,hi in zip(z['sentence'],z['indptr'],z['indptr'][1:]):
                        answer=answers[sid]
                        assert axis[sid]['fold']==held
                        if answer['gold'] is None or answer['reuse']:
                            continue
                        ref=set(map(tuple,answer['gold']));n=len(axis[sid]['words'])
                        for k,(mode,cost) in enumerate(options()):
                            cuts=decode(z['logit'][lo:hi],mode,cost);ends=[0,*cuts,n]
                            spans={(a+1,b) for a,b in zip(ends,ends[1:])}
                            counts[axis[sid]['work']][k]+=(len(ref&spans),len(spans),len(ref))
            scores=np.mean([2*c[:,0]/(c[:,1]+c[:,2]) for c in counts.values()],axis=0)
            for (mode,cost),score in zip(options(),scores):
                settings.append(dict(variant=variant,epoch=epoch,decoder=mode,cost=cost))
                curve.append(float(score))
    idx=int(np.argmax(curve));chosen=settings[idx]
    value=dict(fold=fold,trained=groups,**chosen,selected=idx,settings=settings,curve=curve,
               inner_archives=receipts,protocol_sha256=sha(HERE/'protocol.json'),outer_answers_used=False)
    save(target,value)
    print('DiscUT locked',fold,chosen,'inner',curve[idx],flush=True)
    return value


def predict(fold):
    cfg=select(fold);key=''.join(map(str,cfg['trained']))
    file=archive(cfg['variant'],key,cfg['epoch'],fold)
    target=MODEL/f'fold{fold}/predictions.npz'
    axis=rows(HISTORY/'hartel.jsonl');bits=[]
    with np.load(file,allow_pickle=False) as z:
        ids=z['sentence']
        for sid,lo,hi in zip(ids,z['indptr'],z['indptr'][1:]):
            n=len(axis[sid]['words']);assert hi-lo==n-1
            cuts=decode(z['logit'][lo:hi],cfg['decoder'],cfg['cost'])
            out=np.zeros(n-1,bool);out[np.asarray(cuts,int)-1]=True;bits.append(out)
    tmp=target.with_suffix('.partial.npz')
    np.savez_compressed(tmp,sentence=ids,indptr=np.r_[0,np.cumsum(list(map(len,bits)))],cut=np.concatenate(bits))
    tmp.replace(target)
    save(target.with_suffix('.json'),dict(sha256=sha(target),choice_sha256=sha(target.with_name('choice.json')),
         score_sha256=sha(file),score=str(file.relative_to(MODEL))))


def full_choice():
    locks=[read(MODEL/f'fold{f}/choice.json') for f in range(4)]
    assert all(v['settings']==locks[0]['settings'] for v in locks)
    curve=np.mean([v['curve'] for v in locks],axis=0);idx=int(curve.argmax())
    value=dict(trained=list(range(4)),**locks[0]['settings'][idx],selected=idx,settings=locks[0]['settings'],
               curve=curve.tolist(),derived_from='mean of four sealed inner-selection curves',
               inner_choices={str(f):sha(MODEL/f'fold{f}/choice.json') for f in range(4)})
    save(MODEL/'full/choice.json',value)
    return value


def recount():
    sys.path.insert(0,str(HERE.parent.parent/'phase_12_decision'))
    from evaluate import recount as evaluate
    result=evaluate([MODEL/f'fold{f}/predictions.npz' for f in range(4)],REPORT)
    save(REPORT/'scores.json',result)
    print('DiscUT strict macro',result['clean']['macro_span_f1'],flush=True)


def run(device):
    proof=read(REPORT/'pilot.json')
    assert proof['passed'] and proof['protocol_sha256']==sha(HERE/'protocol.json')
    cache(device);corpus=Corpus()
    for variant in protocol()['variants']:
        for key in KEYS:
            fit(corpus,key,variant,device)
            for epoch in protocol()['training']['saved_epochs']:
                for held in sorted(set(range(4))-set(map(int,key))):
                    export(corpus,variant,key,epoch,held,device)
    for fold in range(4):
        predict(fold)
    chosen=full_choice()
    fit(corpus,'0123',chosen['variant'],device,chosen['epoch'])
    recount()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','equivalence','cache','pilot','run','recount'])
    parser.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    args=parser.parse_args()
    if args.action=='prepare':
        prepare()
    elif args.action=='recount':
        recount()
    else:
        globals()[args.action](configure(args.device))
