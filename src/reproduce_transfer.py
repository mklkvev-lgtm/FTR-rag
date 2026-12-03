"""Refit source-to-target Qwen probes and Qwen-to-Llama transfer (CPU)."""
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from ftr_core import SEED,TAU,fit_stage1,fit_g2,g2_scores
from reproduce_current import DOMAINS,score
ROOT=Path(__file__).resolve().parents[1]
def main():
 ref=json.loads((ROOT/"results/reference/new_experiment_summary.json").read_bytes())["domains"]
 lrref=json.loads((ROOT/"results/reference/llama_transfer_evaluation.json").read_bytes())
 def load(domain,model):
  with np.load(ROOT/f"data/current/features/{domain}_{model}.npz") as z:return {k:z[k] for k in z.files}
 src=load("retrievalqa","qwen");h,e,y=src["hidden"].astype(np.float32),src["entropy"],src["wrong"]
 sc,lr=fit_stage1(h,y);gate=fit_g2(lr.predict_proba(sc.transform(h))[:,1],e,y)
 out={};checks=0
 def check(a,b,label):
  nonlocal checks
  if abs(a-b)>1e-5:raise AssertionError(f"{label}: {a} != {b}")
  checks+=1
 for domain in DOMAINS:
  q=load(domain,"qwen");lh=load(domain,"llama");qh=q["hidden"].astype(np.float32);qe=q["entropy"];qy=q["wrong"]
  qhidden=np.zeros(len(qy))
  for tr,te in StratifiedKFold(5,shuffle=True,random_state=SEED).split(qh,qy):
   scaler,probe=fit_stage1(qh[tr],qy[tr]);qhidden[te]=probe.predict_proba(scaler.transform(qh[te]))[:,1]
  check(roc_auc_score(qy,qhidden),ref[domain]["methods"]["hidden_only"]["auroc"],domain+" qwen hidden")
  keep=(lh["correct"]>=0)&lh["valid"]
  assert np.array_equal(lh["question_id"][keep],q["question_id"])
  h=lh["hidden"][keep].astype(np.float32);e=lh["entropy"][keep];y=1-lh["correct"][keep]
  ps={k:np.zeros(len(y)) for k in ["hidden","entropy","ungated","g2"]}
  for tr,te in StratifiedKFold(5,shuffle=True,random_state=SEED).split(h,y):
   scaler,probe=fit_stage1(h[tr],y[tr]);ps["hidden"][te]=probe.predict_proba(scaler.transform(h[te]))[:,1]
   ent=LogisticRegression().fit(e[tr,None],y[tr]);ps["entropy"][te]=ent.predict_proba(e[te,None])[:,1]
   ps["g2"][te],ps["ungated"][te]=score(h,e,y,tr,te)
  a={k:float(roc_auc_score(y,v)) for k,v in ps.items()}
  for k,v in a.items():check(v,lrref[domain]["llama_auroc"][k],domain+" llama "+k)
  transfer=LogisticRegression().fit(qe[:,None],qy).predict_proba(e[:,None])[:,1]
  ent_auc=float(roc_auc_score(y,transfer));check(ent_auc,lrref[domain]["qwen_entropy_zero_shot_auroc"],domain+" entropy transfer")
  row=dict(qwen_hidden_auc=float(roc_auc_score(qy,qhidden)),llama_auc=a,llama_direct_accuracy=float((1-y).mean()),qwen_entropy_zero_shot_auc=ent_auc)
  if domain!="retrievalqa":
   sg,sl=g2_scores(lr.predict_proba(sc.transform(qh))[:,1],qe,gate)
   row["qwen_cross_domain"]={"g2_auroc":float(roc_auc_score(qy,sg)),"ungated_auroc":float(roc_auc_score(qy,sl))}
   for k,v in row["qwen_cross_domain"].items():check(v,ref[domain]["zero_shot_from_retrievalqa"][k],domain+" cross domain "+k)
  out[domain]=row;print(domain,row,flush=True)
 (ROOT/"results/current_transfer.json").write_text(json.dumps(dict(checks=checks,domains=out),indent=2),encoding="utf-8")
 print(f"PASS: {checks} transfer and ablation checks")
if __name__=="__main__":main()
