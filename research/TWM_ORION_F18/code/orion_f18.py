#!/usr/bin/env python3
"""TWM ORION F18. Paired observational counterfactual training of existing F17 energy.
Offline selection of training/evaluation pairs uses synthetic teacher to ensure different
futures and observable evidence; THIS IS NEVER USED AT MODEL INFERENCE.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, random, sys, time, zipfile
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1]
PFILE=ROOT/'configs/PROTOCOL_FROZEN.json';P=json.loads(PFILE.read_text())
PH=hashlib.sha256(PFILE.read_bytes()).hexdigest()
assert PH==(ROOT/'configs/PROTOCOL_SHA256.txt').read_text().strip()
torch.set_num_threads(1)

def parent(parent_seed):
    dep=ROOT/'dependency';src=dep/'TWM_ORION_F17'/'code'/'orion_f17.py'
    if not src.exists():
        dep.mkdir(exist_ok=True)
        with zipfile.ZipFile(ROOT/'upstream_F17.zip') as z:
            for info in z.infolist():
                x=Path(info.filename)
                if x.is_absolute() or '..' in x.parts:raise ValueError('Unsafe archive path')
            z.extractall(dep)
    if str(src.parent) not in sys.path:sys.path.insert(0,str(src.parent))
    import orion_f17 as f17
    f16,up=f17.load_parent(parent_seed)
    return f17,f16,up

def case_one(f17,f16,up,model_seed,split,i):
    _,f14,_,_,_,_,f9,g,*_=up
    ws=P['world_ids'][split]+model_seed*100003+i*11813
    perms=f16.P['priority_permutations'][split]
    perm=perms[random.Random(ws+17031).randrange(len(perms))]
    graphs=P['dataset']['train_graphs'] if split in ('train','dev') else P['dataset']['exam_graphs']
    bank=f9.f0.TRAIN_COEFF if split in ('train','dev') else f9.f0.HELDOUT_COEFF
    st,pr=f9.f5.new_world(ws,graphs[i%len(graphs)],bank,boundary=True)
    q,_,ds,rs=f14.qpair(st,pr,g,f9)
    support,counts,_=f16.make_support(ws,perm,graphs,bank,g,f14,f9)
    future,mask=f16.observable_teacher_transition(st,pr,perm,f9.f0)
    return {'ws':ws,'perm':perm,'st':st,'pr':pr,'q':q,'support':support,'label':int(mask),'future':future,'counts':counts}

def make_pair(f17,f16,up,model_seed,split,idx):
    _,f14,_,_,_,_,f9,g,*_=up;f0=f9.f0
    name='paired_exam' if split=='exam' else split
    base=P['world_ids'][name]
    laws=f16.P['priority_permutations'][split]
    graphs=P['dataset']['train_graphs'] if split in ('train','dev') else P['dataset']['exam_graphs']
    bank=f0.TRAIN_COEFF if split in ('train','dev') else f0.HELDOUT_COEFF
    # Disjoint, deterministic candidate world IDs. Mining only in data preparation.
    for attempt in range(P['dataset']['max_world_attempts_per_requested_pair']):
        aidx=idx*P['dataset']['max_world_attempts_per_requested_pair']+attempt
        ws=base+model_seed*100003+aidx*11813
        graph=graphs[aidx%len(graphs)]
        st,pr=f9.f5.new_world(ws,graph,bank,boundary=True)
        rng=random.Random(ws+999)
        indexes=list(range(len(laws)));rng.shuffle(indexes)
        # Fast teacher-only mining: compare mask signatures on fixed probe observations
        # before running the expensive learned DeltaNet feature reconstructor.
        query_masks=[f16.offline_mask_for_order(st,pr,law,f0) for law in laws]
        if len(set(query_masks))<2:continue
        sg=[]
        for kprobe in range(4):
            seed=ws+100000000+kprobe*8191
            sx,px=f9.f5.new_world(seed,graphs[kprobe%len(graphs)],bank,boundary=True)
            sg.append((sx,px))
        support_signatures=[tuple(f16.offline_mask_for_order(sx,px,law,f0) for sx,px in sg) for law in laws]
        possible=[(j,k) for j in indexes for k in indexes if j<k and query_masks[j]!=query_masks[k]
                  and support_signatures[j]!=support_signatures[k]]
        rng.shuffle(possible)
        delta_gold,rel_gold=f0.gold_deltas(pr)
        futures={}
        for j,k in possible[:5]:
            mi,mk=query_masks[j],query_masks[k]
            if mi not in futures:futures[mi]=f0.apply_mask(st,pr,delta_gold,rel_gold,mi)[0]
            if mk not in futures:futures[mk]=f0.apply_mask(st,pr,delta_gold,rel_gold,mk)[0]
            if f0.compare_state(futures[mi],futures[mk]):continue
            sa,ca,_=f16.make_support(ws,laws[j],graphs,bank,g,f14,f9)
            sb,cb,_=f16.make_support(ws,laws[k],graphs,bank,g,f14,f9)
            if not torch.allclose(sa,sb,atol=1e-6,rtol=0):
                q,_,delta,rels=f14.qpair(st,pr,g,f9)
                return {'ws':ws,'st':st,'pr':pr,'q':q,'support':torch.stack((sa,sb)),
                        'labels':(mi,mk),'futures':(futures[mi],futures[mk]),
                        'laws':(laws[j],laws[k]),'counts':(ca,cb),'delta':delta,'rels':rels,
                        'graph':graph,'attempts':attempt+1}
    raise RuntimeError(f'Cannot find informative pair for {split} idx={idx}; preregistered cap reached')

def paired_dataset(f17,f16,up,model_seed,split,n):
    t=time.time();rows=[make_pair(f17,f16,up,model_seed,split,i) for i in range(n)]
    print('PAIR DATA',split,model_seed,len(rows),'seconds',round(time.time()-t,2),flush=True)
    return rows

def pack(rows):
    q=torch.stack([x['q'] for x in rows]);s=torch.stack([x['support'] for x in rows]);y=torch.tensor([x['labels'] for x in rows]).long()
    return q,s,y

@torch.no_grad()
def frozen(f17,f16,up,q):return f17.baseline(f16,up,q)

def model_scores(net,q,s,b):
    bs=q.shape[0]
    return net(q[:,None].expand(bs,2,16,122).reshape(-1,16,122),
               s.reshape(-1,4,122),b[:,None].expand(bs,2,16).reshape(-1,16),attention=True).reshape(bs,2,16)

def eval_paired(net,q,s,y,b):
    net.eval()
    with torch.no_grad():
        out=model_scores(net,q,s,b);pr=out.argmax(-1)
        correct=(pr==y)
        mask_changed=(pr[:,0]!=pr[:,1])
        return {'individual_correct':int(correct.sum()),'n':int(correct.numel()),'both_correct':int(correct.all(-1).sum()),
                'pairs':len(y),'predictions_different':int(mask_changed.sum()),'ce':float(F.cross_entropy(out.reshape(-1,16),y.reshape(-1)))}

def train(parent_seed,model_seed):
    assert not (ROOT/'results/EXAM_UNLOCKED').exists(),'EXAM already opened'
    f17,f16,up=parent(parent_seed)
    tr=paired_dataset(f17,f16,up,model_seed,'train',P['dataset']['train_pairs_per_seed'])
    dv=paired_dataset(f17,f16,up,model_seed,'dev',P['dataset']['dev_pairs_per_seed'])
    tq,ts,ty=pack(tr);vq,vs,vy=pack(dv)
    with torch.no_grad():tb=frozen(f17,f16,up,tq);vb=frozen(f17,f16,up,vq)
    res={'parent_seed':parent_seed,'model_seed':model_seed,'protocol_sha256':PH,
         'train_pairs':len(tr),'dev_pairs':len(dv),'train_attempts':sum(x['attempts'] for x in tr),
         'dev_attempts':sum(x['attempts'] for x in dv),'arms':{}}
    for arm in P['training']['arms']:
        torch.manual_seed(model_seed+1801)
        net=f17.QuerySupportEnergy();opt=torch.optim.AdamW(net.parameters(),lr=P['training']['lr'],weight_decay=P['training']['weight_decay'])
        rng=np.random.default_rng(model_seed+677)
        best=(-1,-1,float('-inf'));best_weights=None;best_step=None;hist=[]
        for step in range(1,P['training']['steps']+1):
            ix=torch.as_tensor(rng.integers(len(tr),size=P['training']['batch_pairs']))
            z=model_scores(net,tq[ix],ts[ix],tb[ix]);labels=ty[ix]
            ce=F.cross_entropy(z.reshape(-1,16),labels.reshape(-1))
            loss=ce+P['training']['anchor']*(z-tb[ix,None]).square().mean()
            if arm=='paired_swap':
                ya=labels[:,0,None];yb=labels[:,1,None]
                a=z[:,0].gather(1,ya).squeeze(1)-z[:,0].gather(1,yb).squeeze(1)
                b=z[:,1].gather(1,yb).squeeze(1)-z[:,1].gather(1,ya).squeeze(1)
                # Difference-of-differences is sensitive ONLY to support-driven preference switching.
                loss=loss+P['training']['swap_weight']*F.softplus(P['training']['swap_margin']-(a+b)).mean()
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),P['training']['clip']);opt.step()
            if step in P['training']['eval_steps']:
                met=eval_paired(net,vq,vs,vy,vb);met['step']=step;hist.append(met)
                key=(met['both_correct'],met['individual_correct'],-met['ce'])
                if key>best:
                    best=key;best_step=step;best_weights=copy.deepcopy(net.state_dict())
                net.train()
        ck={'arm':arm,'parent_seed':parent_seed,'model_seed':model_seed,'protocol_sha256':PH,'step':best_step,'state':best_weights}
        cp=ROOT/'checkpoints'/f'{arm}_{model_seed}.pt';torch.save(ck,cp)
        res['arms'][arm]={'step':best_step,'selected_dev':next(v for v in hist if v['step']==best_step),
                          'history':hist,'checkpoint_sha256':hashlib.sha256(cp.read_bytes()).hexdigest()}
        print('TRAIN',model_seed,arm,res['arms'][arm]['selected_dev'],flush=True)
    (ROOT/'results'/f'train_{model_seed}.json').write_text(json.dumps(res,ensure_ascii=False,indent=2)+'\n')

def load(model_seed,arm):
    ck=torch.load(ROOT/'checkpoints'/f'{arm}_{model_seed}.pt',map_location='cpu',weights_only=True)
    assert ck['model_seed']==model_seed and ck['protocol_sha256']==PH and ck['arm']==arm
    import orion_f17 as f17
    m=f17.QuerySupportEnergy();m.load_state_dict(ck['state']);return m.eval()

@torch.no_grad()
def exam(parent_seed,model_seed):
    for row in P['seed_pairs']:
        for arm in P['training']['arms']:
            assert (ROOT/'checkpoints'/f'{arm}_{row['model']}.pt').exists(),'All weights must be frozen'
    (ROOT/'results/EXAM_UNLOCKED').write_text('All F18 models selected via paired DEV before EXAM; no further training.\n')
    f17,f16,up=parent(parent_seed)
    _,f14,_,_,_,_,f9,g,*_=up
    rows=[case_one(f17,f16,up,model_seed,'exam',i) for i in range(P['dataset']['exam_worlds_per_seed'])]
    q=torch.stack([r['q'] for r in rows]);s=torch.stack([r['support'] for r in rows]);y=torch.tensor([r['label'] for r in rows]).long()
    base=frozen(f17,f16,up,q)
    scores={'F17_query_attention':f17.load(921 if parent_seed==821 else 923, 'query_attention')(q,s,base,True)}
    for arm in P['training']['arms']:scores[arm]=load(model_seed,arm)(q,s,base,True)
    out={'protocol_sha256':PH,'parent_seed':parent_seed,'model_seed':model_seed,'metrics':{},'rows':[]}
    for i,row in enumerate(rows):
        ds,rs=f9.f0.candidate_neural(g,row['pr']);r={'ws':row['ws'],'truth_diagnostic':row['label'],'models':{}}
        for arm,z in scores.items():
            pred=int(z[i].argmax());state,diag=f9.f0.apply_mask(row['st'],row['pr'],ds,rs,pred)
            invalid=bool(diag.invalid_numeric or diag.opposed_relations)
            r['models'][arm]={'pred':pred,'mask_exact':pred==row['label'],
                'state_exact':bool(f9.f0.compare_state(state,row['future'])),'invalid':invalid}
        out['rows'].append(r)
    for arm,z in scores.items():
        out['metrics'][arm]={'mask_exact':int((z.argmax(1)==y).sum()),'state_exact':sum(int(r['models'][arm]['state_exact']) for r in out['rows']),
                             'invalid':sum(int(r['models'][arm]['invalid']) for r in out['rows']),'n':len(rows)}
    (ROOT/'results'/f'exam_{model_seed}.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
    print('EXAM',model_seed,out['metrics'],flush=True)

@torch.no_grad()
def paired_exam(parent_seed,model_seed):
    assert (ROOT/'results/EXAM_UNLOCKED').exists()
    f17,f16,up=parent(parent_seed)
    # Respect frozen per-index mining cap. Record impossible slots explicitly rather than
    # changing sampling limits or silently replacing them after EXAM opens.
    rows=[];mining_failures=[]
    for idx in range(P['dataset']['paired_exam_pairs_per_seed']):
        try:rows.append(make_pair(f17,f16,up,model_seed,'exam',idx))
        except RuntimeError as exc:mining_failures.append({'index':idx,'error':str(exc)})
    print('PAIRED EXAM mined',model_seed,len(rows),'failed',len(mining_failures),flush=True)
    if not rows:raise RuntimeError('No eligible paired exam cases within frozen limits')
    q,s,y=pack(rows);base=frozen(f17,f16,up,q)
    out={'model_seed':model_seed,'protocol_sha256':PH,'pairs':len(rows),'mining_failures':mining_failures,
         'requested_pairs':P['dataset']['paired_exam_pairs_per_seed'],'models':{},'records':[]}
    nets={'F17_query_attention':f17.load(921 if parent_seed==821 else 923,'query_attention'),**{arm:load(model_seed,arm) for arm in P['training']['arms']}}
    zz={arm:model_scores(net,q,s,base) for arm,net in nets.items()}
    for arm,z in zz.items():out['models'][arm]=eval_paired(nets[arm],q,s,y,base)
    for i,r in enumerate(rows):
        o={'ws':r['ws'],'labels':r['labels'],'counts':r['counts'],'models':{}}
        for arm,z in zz.items():
            pr=z[i].argmax(-1).tolist()
            o['models'][arm]={'masks':pr,'both_correct':bool(pr==list(r['labels']))}
        out['records'].append(o)
    (ROOT/'results'/f'paired_exam_{model_seed}.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
    print('PAIRED_EXAM',model_seed,out['models'],flush=True)

@torch.no_grad()
def rollout(parent_seed,model_seed):
    assert (ROOT/'results/EXAM_UNLOCKED').exists()
    f17,f16,up=parent(parent_seed)
    _,f14,_,_,_,_,f9,g,*_=up;f0=f9.f0
    nets={'F17_query_attention':f17.load(921 if parent_seed==821 else 923,'query_attention'),**{arm:load(model_seed,arm) for arm in P['training']['arms']}}
    records=[]
    for group,n in P['rollout']['episodes_per_seed'].items():
        graphs=P['dataset']['train_graphs'] if group=='familiar' else P['dataset']['exam_graphs']
        bank=f0.TRAIN_COEFF if group=='familiar' else f0.HELDOUT_COEFF
        law_split='train' if group=='familiar' else 'exam';perms=f16.P['priority_permutations'][law_split]
        for j in range(n):
            ws=P['world_ids']['rollout']+model_seed*100003+j*2273+{'ood':0,'familiar':10000000,'scrambled':20000000}[group]
            perm=perms[(model_seed+j)%len(perms)]
            graph=graphs[j%len(graphs)];size=7 if graph in P['dataset']['train_graphs'] else (8 if graph=='ladder' else 9)
            initial=f0.make_initial(ws,size,graph)
            sup,counts,_=f16.make_support(ws,perm,graphs,bank,g,f14,f9)
            gold=copy.deepcopy(initial);states={k:copy.deepcopy(initial) for k in nets}
            histories={k:{'prefix':90,'stop_at':None,'steps':[]} for k in nets}
            for t in range(P['rollout']['horizon']):
                tick=(t*37+11)%90 if group=='scrambled' else t
                pr=f0.proposals(ws,tick,initial['edges'],bank)
                newgold,gm=f16.observable_teacher_transition(gold,pr,perm,f0)
                for name,net in nets.items():
                    h=histories[name]
                    if h['stop_at'] is not None:continue
                    st=states[name];q,_,ds,rs=f14.qpair(st,pr,g,f9)
                    b=frozen(f17,f16,up,q[None]);logits=net(q[None],sup[None],b,True)
                    pred=int(logits.argmax(-1)[0]);newst,diag=f0.apply_mask(st,pr,ds,rs,pred)
                    invalid=bool(diag.invalid_numeric or diag.opposed_relations)
                    exact=bool(not invalid and f0.compare_state(newst,newgold))
                    if not exact and h['prefix']==90:h['prefix']=t
                    if invalid:h['stop_at']=t+1
                    else:states[name]=newst
                    h['steps'].append({'step':t+1,'pred':pred,'oracle_mask_diagnostic':gm,'exact':exact,'invalid':invalid,
                                        'invalid_numeric':bool(diag.invalid_numeric),'opposed_relations':bool(diag.opposed_relations)})
                gold=newgold
            for name in nets:
                h=histories[name]
                for hh in P['rollout']['horizons']:h[f'H{hh}']=int(h['prefix']>=hh)
            records.append({'ws':ws,'model_seed':model_seed,'group':group,'hidden_rule_diagnostic':perm,'models':histories})
        print('ROLLOUT',model_seed,group,n,flush=True)
    (ROOT/'results'/f'rollout_{model_seed}.json').write_text(json.dumps({'model_seed':model_seed,'records':records},ensure_ascii=False,indent=2)+'\n')

def report():
    exams=[json.loads((ROOT/'results'/f'exam_{r['model']}.json').read_text()) for r in P['seed_pairs']]
    paired=[json.loads((ROOT/'results'/f'paired_exam_{r['model']}.json').read_text()) for r in P['seed_pairs']]
    rolls=[json.loads((ROOT/'results'/f'rollout_{r['model']}.json').read_text()) for r in P['seed_pairs']]
    names=list(exams[0]['metrics']);summary={'project':'TWM ORION','stage':'F18','protocol_sha256':PH,'exam':{},'paired_exam':{},'rollout':{},'gate':{}}
    for name in names:
        summary['exam'][name]={k:sum(e['metrics'][name][k] for e in exams) for k in exams[0]['metrics'][name]}
        summary['paired_exam'][name]={k:sum(e['models'][name][k] for e in paired) for k in paired[0]['models'][name] if isinstance(paired[0]['models'][name][k],int)}
        summary['rollout'][name]={}
        for group in P['rollout']['episodes_per_seed']:
            rs=[r['models'][name] for ro in rolls for r in ro['records'] if r['group']==group]
            summary['rollout'][name][group]={**{f'H{h}':sum(a[f'H{h}'] for a in rs) for h in P['rollout']['horizons']},
                'n':len(rs),'halts':sum(a['stop_at'] is not None for a in rs)}
    a='paired_swap';b='ce_control'
    summary['gate']={'OOD_H90_gain':summary['rollout'][a]['ood']['H90']>summary['rollout'][b]['ood']['H90'],
        'no_familiar_H4_regression':summary['rollout'][a]['familiar']['H4']>=summary['rollout'][b]['familiar']['H4'],
        'unfiltered_exam_state_gain':summary['exam'][a]['state_exact']>summary['exam'][b]['state_exact']}
    summary['decision']='PASS' if all(summary['gate'].values()) else 'REJECT_NO_SYSTEM_GAIN'
    (ROOT/'results'/'SUMMARY.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print('SUMMARY',summary['decision'],json.dumps(summary['exam']),json.dumps(summary['paired_exam']),flush=True)

def tests():
    f17,f16,up=parent(821)
    a=make_pair(f17,f16,up,1021,'train',0)
    assert a['q'].shape==(16,122) and a['support'].shape==(2,4,122)
    assert a['labels'][0]!=a['labels'][1] and not torch.equal(a['support'][0],a['support'][1])
    assert not up[6].f0.compare_state(*a['futures'])
    net=f17.QuerySupportEnergy().eval()
    with torch.no_grad():
        q=a['q'][None];s=a['support'][0,None];b=torch.zeros(1,16)
        p=torch.randperm(16)
        assert torch.allclose(net(q,s,b,True)[:,p],net(q[:,p],s,b[:,p],True),atol=1e-6)
        perm=torch.randperm(4)
        assert torch.allclose(net(q,s,b,True),net(q,s[:,perm],b,True),atol=1e-6)
    for obj in (f17.QuerySupportEnergy.forward,model_scores):
        assert not set(obj.__code__.co_names)&{'gold_deltas','offline_mask_for_order','offline_label','teacher_mask'}
    print('TESTS PASSED: pair informative, same query, no oracle in model, mask/support permutation invariance')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['tests','train','exam','paired_exam','rollout','report']);parser.add_argument('--parent',type=int,default=821);parser.add_argument('--seed',type=int,default=1021)
    args=parser.parse_args();globals()[args.command](args.parent,args.seed) if args.command not in ('tests','report') else globals()[args.command]()
