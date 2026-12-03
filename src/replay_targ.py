"""CPU replay of recovered multi-token TARG aggregate outputs."""
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
ref=json.loads((ROOT/"results/reference/targ_k20_results.json").read_bytes())
def auc(s,w):
 p,n=s[w==1],s[w==0];order=np.argsort(np.r_[p,n]);r=np.empty(len(order),float);r[order]=np.arange(1,len(order)+1)
 return float((r[:len(p)].sum()-len(p)*(len(p)+1)/2)/(len(p)*len(n)))
checks=0
for domain,expected in ref.items():
 with np.load(ROOT/f"data/current/supplementary/targ_{domain}.npz") as z:d={k:z[k] for k in z.files}
 with np.load(ROOT/f"data/current/scores/{domain}.npz") as z:
  pos={str(q):i for i,q in enumerate(z["question_id"])};idx=[pos[str(q)] for q in d["ids"]]
  assert np.array_equal(d["wrong"],z["wrong"][idx]);assert np.array_equal(d["rag"],z["rag"][idx])
 assert len(d["ids"])==expected["n"]
 for field,score in [("k1",d["s1"]),("kK",d["sK"])]:
  got=auc(score,d["wrong"]);key="auroc_"+field;assert abs(got-expected[key])<1e-10,(domain,key,got,expected[key]);checks+=1
  mask=np.zeros(len(score),bool);mask[np.argsort(-score)[:expected["budget"]]]=True
  acc=float(np.where(mask,d["rag"],1-d["wrong"]).mean());assert abs(acc-expected[field+"_acc"])<1e-10;checks+=1
 print(domain,"PASS k1/k20 AUROC and matched-budget accuracy",flush=True)
print(f"PASS: {checks} numeric checks, with question-ID and answer-label alignment")
