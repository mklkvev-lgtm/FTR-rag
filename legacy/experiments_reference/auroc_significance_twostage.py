"""两级定版口径重跑 AUROC 显著性检验（DeLong 配对 + 配对 bootstrap 95% CI + Holm）。

与 auroc_significance.py 唯一差别：FTR_G2 / FTR_linear 改用两级管线
（Stage-1 LR C=0.03 → Stage-2 LR C=1.0 → G2 门控 z_hid，oof_twostage，同 twostage_full_recalc），
其 AUROC 应精确复现 tables_twostage_update.json 源域值（G2 0.8959 / 无门控 0.9025）。
其余基线（DRAGIN-RIND、Adaptive-RAG TF-IDF/LM、Mean/MaxEnt、CtrlA）均为无 FTR 侧改动的
独立分数，直接复用 auroc_significance_scores.npz 存档。

产物: results/deploy/auroc_significance_twostage.json (+ _scores.npz)
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from zs_vs_finetune_at_rho_rr5 import fit_stage1, fit_g2, g2_scores  # noqa: E402

ROOT = Path(".").resolve()
GP = ROOT / "results" / "gen_positions"
DEP = ROOT / "results" / "deploy"
SEED = 20260101
TAU = 0.7
N_BOOT = 10000

# ---- 数据（源域，与 twostage_full_recalc 完全一致）----
z = np.load(GP / "qwen7b_noidk.npz", allow_pickle=True)
H = z["gen1"][:, 18, :].astype(np.float32)
wrong = z["wrong"].astype(int)
ent0 = np.load(GP / "qwen7b_noidk_logits.npz", allow_pickle=True)["entropy"].astype(float)
n = len(wrong)
print("n =", n)


def oof_twostage(H, ent, y, seed=SEED, tau=TAU):
    skf = __import__("sklearn.model_selection", fromlist=["StratifiedKFold"]).StratifiedKFold(
        5, shuffle=True, random_state=seed)
    s_base = np.zeros(len(y)); s_g2 = np.zeros(len(y))
    for tr, te in skf.split(H, y):
        sc1, c1 = fit_stage1(H[tr], y[tr])
        p1_tr = c1.predict_proba(sc1.transform(H[tr]))[:, 1]
        p1_te = c1.predict_proba(sc1.transform(H[te]))[:, 1]
        f = fit_g2(p1_tr, ent[tr], y[tr], tau=tau)
        s_g2[te], s_base[te] = g2_scores(p1_te, ent[te], f)
    return s_g2, s_base


print("computing two-stage OOF scores ...")
s_g2, s_base = oof_twostage(H, ent0, wrong)
auc_g2 = roc_auc_score(wrong, s_g2)
auc_lin = roc_auc_score(wrong, s_base)
print(f"FTR_G2={auc_g2:.4f}  FTR_linear={auc_lin:.4f}")
assert abs(auc_g2 - 0.8959) < 5e-4 and abs(auc_lin - 0.9025) < 5e-4, "口径不一致！"

# ---- 基线分数存档复用 ----
arch = np.load(DEP / "auroc_significance_scores.npz", allow_pickle=True)
methods = {
    "FTR_G2": s_g2,
    "FTR_linear": s_base,
    "DRAGIN_ent_firsttok": arch["DRAGIN_ent_firsttok"].astype(float),
    "DRAGIN_RIND_full": arch["DRAGIN_RIND_full"].astype(float),
    "AdaptiveRAG_TFIDF": arch["AdaptiveRAG_TFIDF"].astype(float),
    "AdaptiveRAG_LM": arch["AdaptiveRAG_LM"].astype(float),
    "MeanEnt": arch["MeanEnt"].astype(float),
    "MaxEnt": arch["MaxEnt"].astype(float),
    "CtrlA_probe": arch["CtrlA_probe"].astype(float),
}
assert np.array_equal(arch["wrong"], wrong)
aucs = {k: float(roc_auc_score(wrong, v)) for k, v in methods.items()}
print("AUROC:", {k: round(v, 4) for k, v in aucs.items()})


# ---- DeLong 配对检验（Sun & Xu 2014 快速实现，与 auroc_significance.py 逐行一致）----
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
    M = len(pos); N = len(neg)
    Tx = _midrank(pos); Ty = _midrank(neg)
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
    M, N = pos.sum(), neg.sum()
    S10 = np.cov(np.vstack([v10a, v10b]), ddof=1)
    S01 = np.cov(np.vstack([v01a, v01b]), ddof=1)
    var = (S10[0, 0] + S10[1, 1] - 2 * S10[0, 1]) / M + (S01[0, 0] + S01[1, 1] - 2 * S01[0, 1]) / N
    d = auc_a - auc_b
    if var <= 0:
        return float(d), 0.0, float("inf"), 0.0
    zscore = d / np.sqrt(var)
    p = 2 * norm.sf(abs(zscore))
    return float(d), float(var), float(zscore), float(p)


def paired_bootstrap(score_a, score_b, y, n_boot=N_BOOT, seed=20260101):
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


pairs = [
    ("FTR_G2", "AdaptiveRAG_LM"),
    ("FTR_G2", "AdaptiveRAG_TFIDF"),
    ("FTR_G2", "DRAGIN_ent_firsttok"),
    ("FTR_G2", "DRAGIN_RIND_full"),
    ("FTR_linear", "AdaptiveRAG_LM"),
    ("FTR_G2", "FTR_linear"),
    ("FTR_G2", "CtrlA_probe"),
    ("FTR_G2", "MeanEnt"),
    ("FTR_G2", "MaxEnt"),
    ("FTR_linear", "CtrlA_probe"),
]
results = {}
raw_p = []
for a, b in pairs:
    d, var, zst, p = delong_paired(methods[a], methods[b], wrong)
    d0, lo, hi, pb = paired_bootstrap(methods[a], methods[b], wrong)
    results[f"{a}_vs_{b}"] = {
        "delta_auroc": round(d, 4),
        "delong_z": round(zst, 3), "delong_p": float(f"{p:.3e}"),
        "boot_ci95": [round(lo, 4), round(hi, 4)],
        "boot_p": float(f"{pb:.3e}"),
    }
    print(f"{a} vs {b}: d={d:.4f} z={zst:.2f} p={p:.3e} CI=[{lo:.4f},{hi:.4f}]", flush=True)
    if a == "FTR_G2" and b != "FTR_linear":
        raw_p.append((f"{a}_vs_{b}", p, pb))

raw = sorted([min(p_d, p_b) for _, p_d, p_b in raw_p])
m = len(raw)
pmap = {name: min(pd, pb) for name, pd, pb in raw_p}
order = sorted(pmap, key=lambda k: pmap[k])
holm_adj = {}
prev = 0.0
for i, k in enumerate(order):
    adj = max(prev, min(1.0, (m - i) * pmap[k]))
    holm_adj[k] = adj
    prev = adj
for k, v in holm_adj.items():
    results[k]["holm_p"] = float(f"{v:.3e}")

out = {
    "caliber": "两级设计（Stage-1 C=0.03→Stage-2 C=1.0→G2 门控 z_hid），seed=20260101, τ=0.7；"
               "基线分数复用 auroc_significance_scores.npz 存档（折种子不变）",
    "n": n, "seed": SEED, "n_boot": N_BOOT,
    "auroc": {k: round(v, 4) for k, v in aucs.items()},
    "tests": results,
}
json.dump(out, open(DEP / "auroc_significance_twostage.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
np.savez(DEP / "auroc_significance_twostage_scores.npz",
         wrong=wrong, FTR_G2=s_g2, FTR_linear=s_base)
print("saved -> results/deploy/auroc_significance_twostage.json")
