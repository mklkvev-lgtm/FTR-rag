"""Cache-based fidelity audit; does not establish the historical origin of 0.993."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
PUB=Path(__file__).resolve().parents[2]
ref=json.loads((PUB/'results/reference/targ_k20_results.json').read_bytes())
report={'audit_date':'2026-12-07','historical_0_993_origin':'not located in searched sources',
        'definition':'cached gap=-first_token_margin; replay gap=log(2/s1-1)',
        'warning':'New cache-based audit, not a recovered historical Pearson log; no fresh GPU replay.', 'domains':{}}
for dom in ref:
 with np.load(PUB/f'data/current/supplementary/targ_{dom}.npz') as t, np.load(PUB/f'data/current/scores/{dom}.npz') as c:
  assert len(set(t['ids']))==len(t['ids'])
  lookup={str(q):i for i,q in enumerate(c['question_id'])}
  ix=[lookup[str(q)] for q in t['ids']]
  assert np.array_equal(t['wrong'],c['wrong'][ix])
  assert np.array_equal(t['rag'],c['rag'][ix])
  a=-c['first_token_margin'][ix].astype(float)
  assert np.all((t['s1']>0)&(t['s1']<=1))
  b=np.log(2/t['s1']-1)
  d=b-a
  within=float(np.mean(abs(d)<.01))
  assert within==ref[dom]['agree']
  r=dict(n=len(a),gap_pearson=float(np.corrcoef(a,b)[0,1]),gap_spearman=float(spearmanr(a,b).statistic),
    within_0_01=within,absolute_error_mean=float(np.mean(abs(d))),absolute_error_p95=float(np.quantile(abs(d),.95)),
    signed_error_mean=float(d.mean()),transformed_score_pearson=float(np.corrcoef(2/(1+np.exp(a)),t['s1'])[0,1]))
  report['domains'][dom]=r
  print(dom,r)
(PUB/'results/reference/targ_fidelity_audit_20261207.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
