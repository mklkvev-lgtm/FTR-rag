"""Self-RAG（修复判据）在表 2b 口径下的分配质量指标（其原生 1271 题子集）。

用 selfrag_fixed_predictions.jsonl 的连续检索概率 p_retrieval 作为路由分数，
对每题的两路答案（无检索 answer_nr / 检索 answer_ret）按 src.evaluation.score_prediction
的 match 口径打正确性标签，然后按表 2b 同款公式计算：
  AUROC、分配准确率、不能答/能答触发率、漏救回/误拖累
在两个工作点：
  (1) 检索率匹配 0.543（按 p_retrieval 分位数取 top-k，与主表固定预算同预算）
  (2) tau=0.1（其最优操作点，检索率 91.4%）
sanity check: tau=0.1 聚合 match 应复现 29.4%@91.4%。

产物：results/deploy/selfrag_alloc_quality.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path("D:/py_project/GAG/RetrievalQA")
sys.path.insert(0, str(ROOT))
from src.evaluation import score_prediction  # noqa: E402
from experiments.nq_transfer.selfrag_fix_rerun import postprocess  # noqa: E402

DEP = ROOT / "results" / "deploy"
rows = [json.loads(l) for l in open(DEP / "selfrag_fixed_predictions.jsonl", encoding="utf-8")]
probs = {json.loads(l)["question_id"]: json.loads(l)["score_norm"]
         for l in open(DEP / "selfrag_first_token_probs.jsonl", encoding="utf-8")}
n = len(rows)

score = np.array([probs[r["question_id"]] for r in rows], dtype=float)
corr_nr = np.array([score_prediction(postprocess(r["answer_nr"]), r["ground_truth"] or [])["match_score"]
                    for r in rows], dtype=int)
corr_ret = np.array([score_prediction(postprocess(r["answer_ret"]), r["ground_truth"] or [])["match_score"]
                     for r in rows], dtype=int)
wrong = 1 - corr_nr                      # 标签：无检索路径错误（= 不能答）
rescue = (corr_nr == 0) & (corr_ret == 1)
hurt = (corr_nr == 1) & (corr_ret == 0)

# sanity: tau=0.1 复现
m01 = score > 0.1
agg01 = np.where(m01, corr_ret, corr_nr).mean() * 100
print(f"sanity tau=0.1: rho={m01.mean()*100:.1f}%  match={agg01:.1f}% (expect 91.4/29.4)")


def alloc_metrics(mask: np.ndarray, tag: str) -> dict:
    alloc = (((wrong == 1) & mask) | ((wrong == 0) & ~mask)).sum() / n
    return {
        "operating_point": tag,
        "retrieval_rate": round(float(mask.mean()), 4),
        "auroc": round(float(roc_auc_score(wrong, score)), 4),
        "alloc_acc": round(float(alloc), 4),
        "rate_cannot": round(float(mask[wrong == 1].mean()), 4),
        "rate_can": round(float(mask[wrong == 0].mean()), 4),
        "miss_rescue": int((rescue & ~mask).sum()),
        "false_hurt": int((hurt & mask).sum()),
        "n": n,
        "wrong_rate": round(float(wrong.mean()), 4),
    }


k543 = int(round(n * 0.543))
order = np.argsort(-score)
m543 = np.zeros(n, dtype=bool)
m543[order[:k543]] = True

out = {
    "caliber": "n=1271 原生子集；标签=Self-RAG 原生生成器两路答案 match；分数=p_retrieval；与表 2b 主表（n=2468、Qwen 标签）不同口径，仅供分配质量行为参照",
    "at_rho_0.543": alloc_metrics(m543, "rho matched 0.543"),
    "at_tau_0.1_best": alloc_metrics(m01, "tau=0.1 best"),
}
print(json.dumps(out, ensure_ascii=False, indent=1))
json.dump(out, open(DEP / "selfrag_alloc_quality.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("saved -> results/deploy/selfrag_alloc_quality.json")
