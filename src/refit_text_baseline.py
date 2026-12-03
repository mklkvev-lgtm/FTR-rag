"""Rebuild the TF-IDF/LR proxy on the same five folds (not full Adaptive-RAG)."""
import json
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from ftr_core import SEED
from reproduce_current import DOMAINS
ROOT=Path(__file__).resolve().parents[1]
for domain in DOMAINS:
 with np.load(ROOT/f"data/current/scores/{domain}.npz") as z:ids=z["question_id"];y=z["wrong"];ref=z["tfidf_question_proxy"]
 rows={r["question_id"]:r["question"] for r in map(json.loads,(ROOT/f"data/current/questions/{domain}.jsonl").open(encoding="utf-8"))}
 texts=np.array([rows[q] for q in ids]);scores=np.zeros(len(y))
 for tr,te in StratifiedKFold(5,shuffle=True,random_state=SEED).split(texts,y):
  v=TfidfVectorizer(ngram_range=(1,2),min_df=2);x=v.fit_transform(texts[tr]);lr=LogisticRegression(class_weight="balanced").fit(x,y[tr]);scores[te]=lr.predict_proba(v.transform(texts[te]))[:,1]
 assert np.allclose(scores,ref,rtol=1e-5,atol=1e-6),domain
 print(domain,"PASS TF-IDF/LR refit",flush=True)
