#!/usr/bin/env python3
"""Post-unlock descriptive diagnostics. NOT used for checkpoint selection."""
import json, hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
ex=[json.loads((ROOT/'results'/f'exam_{s}.json').read_text()) for s in (1021,1023)]
pe=[json.loads((ROOT/'results'/f'paired_exam_{s}.json').read_text()) for s in (1021,1023)]
ro=[json.loads((ROOT/'results'/f'rollout_{s}.json').read_text()) for s in (1021,1023)]
arms=('F17_query_attention','ce_control','paired_swap')
rows=[r for x in ex for r in x['rows']]
rng=np.random.default_rng(180002)
mat=np.array([[int(row['models'][a]['state_exact']) for a in arms] for row in rows])
boot=rng.integers(0,len(rows),size=(5000,len(rows)))
paired_diff=100*(mat[:,2]-mat[:,1])
bootstrap=100*(mat[boot,2].mean(1)-mat[boot,1].mean(1))
first_errors={};halts={};invalid_types={}
for a in arms:
    cases=[r['models'][a] for x in ro for r in x['records']]
    first_errors[a]={'first_error_invalid':sum(bool(c['steps'] and c['steps'][0]['invalid']) for c in cases),
                      'first_error_valid_wrong':sum(bool(c['steps'] and not c['steps'][0]['exact'] and not c['steps'][0]['invalid']) for c in cases),
                      'prefix_0':sum(c['prefix']==0 for c in cases), 'n':len(cases)}
    invalid_types[a]={'invalid_numeric_steps':sum(int(t['invalid_numeric']) for c in cases for t in c['steps']),
                      'opposed_relations_steps':sum(int(t['opposed_relations']) for c in cases for t in c['steps'])}
    halts[a]={'n':len(cases),'halted':sum(c['stop_at'] is not None for c in cases),
              'mean_stop_at':float(np.mean([c['stop_at'] for c in cases if c['stop_at'] is not None]))}
results={'stage':'TWM ORION F18','kind':'POSTHOC_DESCRIPTIVE_NOT_PROMOTION',
 'protocol_sha256':hashlib.sha256((ROOT/'configs'/'PROTOCOL_FROZEN.json').read_bytes()).hexdigest(),
 'unfiltered_exam_n':len(rows),
 'paired_state_gain_swap_vs_ce_pp':float(paired_diff.mean()),
 'paired_bootstrap_95pp':list(map(float,np.quantile(bootstrap,[0.025,0.975]))),
 'paired_exam_expected':48,'paired_exam_actual':sum(x['pairs'] for x in pe),
 'paired_exam_mining_failures':[{'seed':x['model_seed'],**m} for x in pe for m in x.get('mining_failures',[])],
 'first_errors':first_errors,'halts':halts,'invalid_types':invalid_types}
(ROOT/'results'/'POSTHOC_ANALYSIS.json').write_text(json.dumps(results,indent=2,ensure_ascii=False)+'\n')
print(json.dumps(results,ensure_ascii=False,indent=2))
