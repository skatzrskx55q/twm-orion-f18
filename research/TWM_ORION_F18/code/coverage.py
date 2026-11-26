#!/usr/bin/env python3
"""Posthoc teacher-only EXAM expressivity audit; NEVER used for inference/training/checkpoint selection."""
from pathlib import Path
import sys,json,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
import orion_f18 as f18
result={'stage':'TWM ORION F18','kind':'POSTHOC_EXPRESSIVITY_AUDIT','seeds':[]}
for parent_seed,model_seed in ((821,1021),(823,1023)):
    f17,f16,up=f18.parent(parent_seed);f9=up[6];g=up[7];f0=f9.f0
    n=f18.P['dataset']['exam_worlds_per_seed'];cover=0;truth=0;multi=0;invalid_gold=0;both=0
    t=time.time()
    for i in range(n):
        row=f18.case_one(f17,f16,up,model_seed,'exam',i)
        d,r=f0.candidate_neural(g,row['pr']);correct=[]
        for mask in range(16):
            state,diag=f0.apply_mask(row['st'],row['pr'],d,r,mask)
            if f0.compare_state(state,row['future']) and not diag.invalid_numeric and not diag.opposed_relations:
                correct.append(mask)
        cover+=bool(correct)
        multi+=len(correct)>1
        truth+=row['label'] in correct
        gold_d,gold_r=f0.gold_deltas(row['pr'])
        gs,gdiag=f0.apply_mask(row['st'],row['pr'],gold_d,gold_r,row['label'])
        invalid_gold+=bool(gdiag.invalid_numeric or gdiag.opposed_relations)
        both+=f0.compare_state(gs,row['future'])
    result['seeds'].append({'parent':parent_seed,'model':model_seed,'n':n,'future_covered':cover,
      'teacher_mask_in_neural_coverage':truth,'multiple_mask_explanations':multi,
      'teacher_future_exact':both,'gold_invalid':invalid_gold,'seconds':round(time.time()-t,2)})
    print('COVERAGE',model_seed,result['seeds'][-1],flush=True)
(ROOT/'results'/'POSTHOC_COVERAGE.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
