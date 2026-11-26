#!/usr/bin/env python3
"""Recheck held-out scores from frozen checkpoints; no oracle in scorer."""
from pathlib import Path
import sys,json,hashlib
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
import orion_f18 as f18
assert f18.PH==(ROOT/'configs/PROTOCOL_SHA256.txt').read_text().strip()
f18.tests()
for parent_seed,model_seed in ((821,1021),(823,1023)):
    f17,f16,up=f18.parent(parent_seed)
    f9=up[6];g=up[7]
    original=json.loads((ROOT/'results'/f'exam_{model_seed}.json').read_text())
    for i in (0,1,2,3):
        row=f18.case_one(f17,f16,up,model_seed,'exam',i)
        q=row['q'][None];s=row['support'][None];b=f18.frozen(f17,f16,up,q)
        nets={'F17_query_attention':f17.load(921 if parent_seed==821 else 923,'query_attention'),
              'ce_control':f18.load(model_seed,'ce_control'),'paired_swap':f18.load(model_seed,'paired_swap')}
        ds,rs=f9.f0.candidate_neural(g,row['pr'])
        for name,net in nets.items():
            with torch.no_grad():pred=int(net(q,s,b,True).argmax(-1)[0])
            st,diag=f9.f0.apply_mask(row['st'],row['pr'],ds,rs,pred)
            expected=original['rows'][i]['models'][name]
            assert pred==expected['pred']
            assert bool(diag.invalid_numeric or diag.opposed_relations)==expected['invalid']
            assert f9.f0.compare_state(st,row['future'])==expected['state_exact']
    print('RECHECK EXAM',model_seed,'4 worlds x 3 models match',flush=True)
# Ensure normal scorer never references offline synthetic teacher.
for fn in (f17.QuerySupportEnergy.forward,f18.model_scores):
    assert not set(fn.__code__.co_names)&{'offline_mask_for_order','offline_label','observable_teacher_transition'}
print('REPRO CHECK PASSED')
