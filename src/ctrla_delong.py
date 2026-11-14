# -*- coding: utf-8 -*-
"""CtrlA-style 探针对照的逐题分数复算 + 同折配对 DeLong 检验（纯 CPU）。

回答审稿问题：表 A1 中 CtrlA-style 行的 AUROC 0.885 与 "与 FTR_G2 差异不显著
（DeLong p=0.82）"是否有逐题分数与可复算脚本支撑。

数据与口径（与存档 experiments_reference/auroc_significance.py 逐行一致）：
  - 特征：data/features/retrievalqa_qwen7b.npz（H=L18 首 token 隐状态 3584 维、
    entropy=首 token 标准化熵、wrong=不检索直接回答正误），n=2468（源域 RetrievalQA）
  - CtrlA_probe：仅隐状态线性探针 LR(C=1.0, liblinear, balanced) 5 折 OOF，
    折种子 20260101（与 FTR 主表同折 → 同折配对检验成立）
    （CtrlA, Liu et al., Findings of ACL 2025 的受控复现：仅保留其"隐状态置信探针"
    核心思想，按本文统一协议实现；非官方 RePE 流水线）
  - FTR_linear / FTR_G2：src/ftr_probe.oof_base_g2（与存档实现逐行一致）
  - AdaptiveRAG_LM：bge embedding + LR(C=1.0, 非均衡) 5 折 OOF，折种子 20240613
    （与表 2b unified_baseline_compare 同折）

检验：DeLong 配对（Sun & Xu 2014 快速实现）+ 10,000 次配对 bootstrap 95% CI。

核对锚点（来自 data/paper_results/auroc_significance.json 与
auroc_significance_scores.npz 的存档逐题分数）：
  CtrlA_probe AUROC = 0.8850
  FTR_G2   vs CtrlA_probe：Δ=-0.0013，DeLong p=0.8172（不显著）
  FTR_linear vs CtrlA_probe：Δ=+0.0065，DeLong p=0.0090
  FTR_linear vs AdaptiveRAG_LM：Δ=+0.0521，DeLong p=7.6e-11

运行：python src/ctrla_delong.py   （约 1~2 分钟）
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG / "src"))

from ftr_probe import oof_base_g2  # noqa: E402  与存档实现逐行一致

SEED = 20260101        # FTR / CtrlA 探针折种子（主表系）
BASE_SEED = 20240613   # Adaptive-RAG 基线折种子（表 2b 系）
N_BOOT = 10000

FEATURES = PKG / "data/features/retrievalqa_qwen7b.npz"
BGE = PKG / "data/features/qwen7b_noidk_bge_emb.npz"
SCORES_NPZ = PKG / "data/paper_results/auroc_significance_scores.npz"
REF_JSON = PKG / "data/paper_results/auroc_significance.json"


# ---- CtrlA-style 探针：仅隐状态 LR，5 折 OOF（与存档 lr_oof_balanced 一致）----
def lr_oof_balanced(X, y, seed=SEED):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    for tr, te in skf.split(X, y):
        c = LogisticRegression(C=1.0, max_iter=1000, solver="liblinear",
                               class_weight="balanced").fit(X[tr], y[tr])
        oof[te] = c.predict_proba(X[te])[:, 1]
    return oof


def lr_oof(X, y, seed=BASE_SEED):
    """AdaptiveRAG_LM 口径：C=1.0，非均衡，折种子 20240613。"""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    for tr, te in skf.split(X, y):
        c = LogisticRegression(C=1.0, max_iter=1000).fit(X[tr], y[tr])
        oof[te] = c.predict_proba(X[te])[:, 1]
    return oof


# ---- DeLong 配对检验（Sun & Xu 2014，与存档实现一致）----
def _midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T + 1
    return T2


def _auc_and_struct(pos, neg):
    M = len(pos)
    N = len(neg)
    Tx = _midrank(pos)
    Ty = _midrank(neg)
    Tz = _midrank(np.concatenate([pos, neg]))
    auc = (Tz[:M].sum() - M * (M + 1) / 2) / (M * N)
    v01 = (Tz[:M] - Tx) / N
    v10 = 1 - (Tz[M:] - Ty) / M
    return auc, v01, v10


def delong_paired(score_a, score_b, y):
    pos = y == 1
    xa, xb = score_a[pos], score_b[pos]
    neg = ~pos
    na, nb = score_a[neg], score_b[neg]
    auc_a, v01a, v10a = _auc_and_struct(xa, na)
    auc_b, v01b, v10b = _auc_and_struct(xb, nb)
    M, N = int(pos.sum()), int(neg.sum())
    S10 = np.cov(np.vstack([v10a, v10b]), ddof=1)
    S01 = np.cov(np.vstack([v01a, v01b]), ddof=1)
    var = (S10[0, 0] + S10[1, 1] - 2 * S10[0, 1]) / M + (S01[0, 0] + S01[1, 1] - 2 * S01[0, 1]) / N
    d = auc_a - auc_b
    if var <= 0:
        return float(d), 0.0, float("inf"), 0.0
    zscore = d / np.sqrt(var)
    p = 2 * norm.sf(abs(zscore))
    return float(d), float(var), float(zscore), float(p)


def paired_bootstrap(score_a, score_b, y, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    d0 = roc_auc_score(y, score_a) - roc_auc_score(y, score_b)
    deltas = np.empty(n_boot)
    for b in range(n_boot):
        s = rng.choice(idx, size=len(idx), replace=True)
        if len(np.unique(y[s])) < 2:
            deltas[b] = 0.0
            continue
        deltas[b] = roc_auc_score(y[s], score_a[s]) - roc_auc_score(y[s], score_b[s])
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p = 2 * min((deltas <= 0).mean(), (deltas >= 0).mean())
    return float(d0), float(lo), float(hi), float(max(p, 1 / n_boot))


def main():
    # 1. 包内特征（float16 存储 → 复算时转 float32）
    z = np.load(FEATURES, allow_pickle=True)
    H = z["H"].astype(np.float32)
    ent = z["entropy"].astype(float)
    wrong = z["wrong"].astype(int)
    print(f"features: H{H.shape} ent{ent.shape} wrong{wrong.shape} "
          f"(wrong rate {wrong.mean():.4f})")

    # 2. 复算三个分数列
    print("computing OOF scores (5-fold, seed=20260101 / 20240613) ...")
    s_base, s_g2 = oof_base_g2(H, ent, wrong)
    s_ctrla = lr_oof_balanced(H, wrong, seed=SEED)
    emb = np.load(BGE, allow_pickle=True)["bge_emb"].astype(np.float32)
    s_lm = lr_oof(emb, wrong, seed=BASE_SEED)

    # 3. 与存档逐题分数逐列核对（AUROC 四位小数一致 + 分数相关）
    print("\n[anchor 1] 复算 vs 存档逐题分数（auroc_significance_scores.npz）")
    ref = np.load(SCORES_NPZ, allow_pickle=True)
    assert (ref["wrong"] == wrong).all(), "标签不一致"
    recomputed = {"FTR_linear": s_base, "FTR_G2": s_g2,
                  "AdaptiveRAG_LM": s_lm, "CtrlA_probe": s_ctrla}
    ok1 = True
    for name, s in recomputed.items():
        r = ref[name].astype(np.float64)
        auc_r, auc_s = roc_auc_score(wrong, r), roc_auc_score(wrong, s)
        corr = np.corrcoef(r, s)[0, 1]
        ok = abs(auc_r - auc_s) < 5e-4 and corr > 0.999
        ok1 &= ok
        print(f"  {name:16s} 存档AUROC={auc_r:.4f} 复算={auc_s:.4f} "
              f"分数相关={corr:.6f} {'OK' if ok else 'MISMATCH'}")

    # 4. 复算 DeLong 检验 vs 存档 JSON 锚点
    print("\n[anchor 2] 复算 DeLong 检验 vs auroc_significance.json")
    refj = json.load(open(REF_JSON, encoding="utf-8"))
    tests = refj.get("tests", refj.get("delong", {}))
    pairs = [("FTR_G2", s_g2, "CtrlA_probe", s_ctrla),
             ("FTR_linear", s_base, "CtrlA_probe", s_ctrla),
             ("FTR_linear", s_base, "AdaptiveRAG_LM", s_lm)]
    ok2 = True
    for a, sa, b, sb in pairs:
        d, var, zst, p = delong_paired(sa, sb, wrong)
        _, lo, hi, _ = paired_bootstrap(sa, sb, wrong)
        t = tests[f"{a}_vs_{b}"]
        ok = (abs(d - t["delta_auroc"]) < 5e-4 and abs(p - t["delong_p"]) < 5e-3
              and abs(zst - t["delong_z"]) < 5e-2)
        ok2 &= ok
        print(f"  {a} vs {b}: Δ={d:+.4f} (存档 {t['delta_auroc']:+.4f}), "
              f"z={zst:.3f} (存档 {t['delong_z']:.3f}), "
              f"p={p:.4g} (存档 {t['delong_p']:.4g}), "
              f"boot95%CI=[{lo:.4f},{hi:.4f}] {'OK' if ok else 'MISMATCH'}")

    # 5. 论文表 A1 引用锚点
    auc_ctrla = roc_auc_score(wrong, s_ctrla)
    auc_g2 = roc_auc_score(wrong, s_g2)
    print("\n[anchor 3] 论文表 A1 CtrlA-style 行")
    print(f"  CtrlA_probe AUROC = {auc_ctrla:.4f}  (论文 0.885)")
    print(f"  FTR_G2 AUROC      = {auc_g2:.4f}  (论文 0.884)")
    print(f"  同折配对 DeLong p = {delong_paired(s_g2, s_ctrla, wrong)[3]:.4f}  (论文 p=0.82)")

    print("\n==== 全部一致 ====" if ok1 and ok2 else "==== 存在不一致项 ====")
    return 0 if ok1 and ok2 else 1


if __name__ == "__main__":
    raise SystemExit(main())
