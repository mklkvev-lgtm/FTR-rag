"""Replay current manuscript routing results; optionally refit probes on exported features."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from ftr_core import SEED, TAU, fit_stage1, fit_g2, g2_scores, alloc, max_skip_at_pp
ROOT=Path(__file__).resolve().parents[1]
DOMAINS=("retrievalqa","nq","squad","hotpot","triviaqa")
def score(h,e,y,tr,ev):
 sc,lr=fit_stage1(h[tr],y[tr]); f=fit_g2(lr.predict_proba(sc.transform(h[tr]))[:,1],e[tr],y[tr])
 return g2_scores(lr.predict_proba(sc.transform(h[ev]))[:,1],e[ev],f)
def cutoff(s,w,r):
 order=np.argsort(-s,kind="stable"); ordered=s[order]
 ends=np.r_[0,np.flatnonzero(ordered[:-1]!=ordered[1:])+1,len(s)]
 gain=np.r_[0,np.cumsum((r-(1-w))[order])]
 k=ends[np.flatnonzero((r.sum()-(1-w).sum()-gain[ends])*100<=len(s))[0]]
 return float(ordered[k-1]) if k else None
def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--refit",action="store_true");parser.add_argument("--domain",choices=DOMAINS);args=parser.parse_args()
 reference=json.loads((ROOT/"results/reference/new_experiment_summary.json").read_bytes())["domains"]
 manifest=json.loads((ROOT/"data/current/manifest.json").read_bytes())
 for name,info in manifest.items():
  f=ROOT/name
  if hashlib.sha256(f.read_bytes()).hexdigest()!=info["sha256"]:raise ValueError(f"Checksum mismatch: {name}")
 checks=0;out={}
 def check(actual,expected,label,tol=5e-5):
  nonlocal checks
  if abs(actual-expected)>tol:raise AssertionError(f"{label}: {actual} != {expected}")
  checks+=1
 for domain in ([args.domain] if args.domain else DOMAINS):
  with np.load(ROOT/f"data/current/scores/{domain}.npz") as z:d={k:z[k] for k in z.files}
  w=d["wrong"].astype(int);r=d["rag"].astype(int);n=len(w);ref=reference[domain]
  assert len(set(d["question_id"]))==n
  if args.refit:
   with np.load(ROOT/f"data/current/features/{domain}_qwen.npz") as z:
    assert np.array_equal(d["question_id"],z["question_id"]);h=z["hidden"].astype(np.float32);e=z["entropy"]
   fixed=np.zeros(n);linear=np.zeros(n);frozen=np.zeros(n,bool)
   for fold,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=SEED).split(h,w)):
    fixed[te],linear[te]=score(h,e,w,tr,te)
    fit,val=train_test_split(tr,test_size=.25,random_state=SEED+fold,stratify=w[tr])
    scored=score(h,e,w,fit,np.r_[val,te])[0];threshold=cutoff(scored[:len(val)],w[val],r[val])
    frozen[te]=scored[len(val):]>=threshold if threshold is not None else False
   for key,values in dict(fixed_g2=fixed,ungated=linear).items():
    check(float(np.max(np.abs(values-d[key]))),0,domain+" refit "+key,tol=1e-5)
   assert np.array_equal(frozen,d["frozen_fixed_g2"])
   d.update(fixed_g2=fixed,ungated=linear,frozen_fixed_g2=frozen)
  methods={}
  for key in ("first_token_margin","first_token_entropy","tfidf_question_proxy","ungated","fixed_g2"):
   a=float(roc_auc_score(w,d[key]));saving=max_skip_at_pp(d[key],w,r);fixed=alloc(d[key],w,r,int(w.sum()))
   check(a,ref["methods"][key]["auroc"],domain+key+" auc")
   check(saving,ref["methods"][key]["max_saving_at_1pp"],domain+key+" saving")
   check(fixed["acc"],ref["fixed_budget"]["metrics"][key]["acc"],domain+key+" accuracy")
   methods[key]=dict(auroc=a,retrospective_saving=saving,exact_budget=fixed)
  masks={}
  for key in ("ungated","fixed_g2","tuned_g2"):
   mask=d["frozen_"+key].astype(bool);accuracy=float(np.where(mask,r,1-w).mean());saving=float((~mask).mean());loss=100*(r.mean()-accuracy)
   check(accuracy,ref["frozen"][key]["accuracy"],domain+key+" frozen accuracy")
   check(saving,ref["frozen"][key]["saving"],domain+key+" frozen saving")
   masks[key]=dict(accuracy=accuracy,saving=saving,loss_pp=loss)
  out[domain]=dict(n=n,direct=float((1-w).mean()),always=float(r.mean()),methods=methods,frozen=masks)
  print(f"{domain:12} n={n:4} G2 AUROC={methods['fixed_g2']['auroc']:.4f} exact acc={methods['fixed_g2']['exact_budget']['acc']:.4f} retrospective saving={100*methods['fixed_g2']['retrospective_saving']:.2f}%",flush=True)
 target=ROOT/"results"/("current_refit.json" if args.refit else "current_replay.json")
 target.write_text(json.dumps(dict(checks=checks,refit=args.refit,domains=out),indent=2),encoding="utf-8")
 print(f"PASS: {checks} reference checks; {target}")
if __name__=="__main__":main()
