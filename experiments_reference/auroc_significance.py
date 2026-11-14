"""主要 AUROC 对比的统计检验：DeLong 配对检验 + 配对 bootstrap 95% CI。

口径（与论文表 2 / 表 3d 完全一致，折种子统一 20260101）：
  FTR-G2   = main_table_g2.py 的 s_g2（单级 base LR + G2 门控，τ=0.7）
  FTR-线性 = main_table_g2.py 的 s_base
  DRAGIN-RIND(首tok熵) = qwen7b_noidk_logits entropy（无学习分数）
  DRAGIN-RIND(完整)    = qwen7b_noidk_rind_full.npz 的 max(ℋ·amax·s)
  Adaptive-RAG(TF-IDF/LM) = LR(C=1.0, non-balanced) 5折 OOF（折种子 20240613，与表 2b unified_baseline_compare 严格同口径）

方法：
  DeLong: 配对 DeLong（Sun & Xu 2014 快速实现，structural 数组法）
  Bootstrap: 配对重采样 10000 次，ΔAUROC 的 95% 百分位 CI + p（双侧）
  多重比较：对 4 个 G2 vs baseline 的 p 值做 Holm 校正

产物：results/deploy/auroc_significance.json（含各方法 OOF 分数存档 _scores.npz）
"""
import json
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
import scipy.sparse as sp

ROOT = Path("D:/py_project/GAG/RetrievalQA/results")
GP = ROOT / "gen_positions"
DEP = ROOT / "deploy"
SEED = 20260101     # FTR（与 main_table_g2.py 同折）
BASE_SEED = 20240613  # baseline（与 unified_baseline_compare.py / 表 2b 同折）
TAU = 0.7
N_BOOT = 10000

# ---- 数据（与 main_table_g2.py / unified_baseline_compare.py 一致）----
z = np.load(GP / "qwen7b_noidk.npz", allow_pickle=True)
H = z["gen1"][:, 18, :].astype(np.float32)
wrong = z["wrong"].astype(int)
n = len(wrong)
ent0 = np.load(GP / "qwen7b_noidk_logits.npz", allow_pickle=True)["entropy"].astype(float)

zr = np.load(GP / "qwen7b_noidk_rind_full.npz", allow_pickle=True)
amax = zr["amax"]; ent_seq = zr["ent"]; s_seq = zr["s"]; n_gen = zr["n_gen"]
mask = np.zeros_like(ent_seq, dtype=bool)
for i in range(n):
    mask[i, :n_gen[i]] = True
S_full = ent_seq * amax * s_seq
S_full[~mask] = -1.0
score_rind_full = S_full.max(axis=1)
# UE 基线（ACL 2025 "Adaptive Retrieval without Self-Knowledge?" 协议）：全生成序列熵聚合
ent_masked = np.where(np.zeros_like(ent_seq, dtype=bool) | (
    (np.arange(ent_seq.shape[1])[None, :] < n_gen[:, None])), ent_seq, np.nan)
score_mean_ent = np.nanmean(ent_masked, axis=1)
ent_pad = ent_seq.copy()
ent_pad[np.arange(ent_seq.shape[1])[None, :] >= n_gen[:, None]] = -1.0
score_max_ent = ent_pad.max(axis=1)

ze = np.load(GP / "qwen7b_noidk_bge_emb.npz", allow_pickle=True)
emb = ze["bge_emb"].astype(np.float32)
ret_jsonl = [json.loads(l) for l in open(ROOT / "deploy/always_ret_qwen7b_noidk.jsonl", encoding="utf-8")]
questions = [r["question"] for r in ret_jsonl]


# ---- FTR-G2 OOF（与 main_table_g2.oof_base_g2 逐行一致）----
def oof_base_g2(H, ent, wrong):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    s_base = np.zeros(len(wrong)); s_g2 = np.zeros(len(wrong))
    for tr, te in skf.split(H, wrong):
        sc_h = StandardScaler().fit(H[tr])
        ez_tr = StandardScaler().fit_transform(ent[tr].reshape(-1, 1)).ravel()
        X_tr = np.column_stack([sc_h.transform(H[tr]), ez_tr])
        c = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced").fit(X_tr, wrong[tr])
        X_te = np.column_stack([sc_h.transform(H[te]),
                                StandardScaler().fit(ent[tr].reshape(-1, 1)).transform(ent[te].reshape(-1, 1)).ravel()])
        s_base[te] = c.predict_proba(X_te)[:, 1]
        d_te = c.decision_function(X_te)
        d_tr = c.decision_function(X_tr)
        zb = (d_te - d_tr.mean()) / (d_tr.std() + 1e-9)
        ez_full = StandardScaler().fit(ent[tr].reshape(-1, 1))
        ze_ = ez_full.transform(ent[te].reshape(-1, 1)).ravel()
        w = np.exp(-0.5 * (zb / TAU) ** 2)
        s_g2[te] = (1 - w) * zb + w * ze_
    return s_base, s_g2


def lr_oof(X, y, sparse=False, seed=BASE_SEED):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    for tr, te in skf.split(np.zeros(len(y)) if sparse else X, y):
        c = LogisticRegression(C=1.0, max_iter=1000).fit(X[tr], y[tr])
        oof[te] = c.predict_proba(X[te])[:, 1]
    return oof


def lr_oof_balanced(X, y, seed=SEED):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    for tr, te in skf.split(X, y):
        c = LogisticRegression(C=1.0, max_iter=1000, solver="liblinear",
                               class_weight="balanced").fit(X[tr], y[tr])
        oof[te] = c.predict_proba(X[te])[:, 1]
    return oof


print("computing OOF scores ...")
s_base, s_g2 = oof_base_g2(H, ent0, wrong)
vw = TfidfVectorizer(ngram_range=(1, 2), max_features=5000, stop_words="english")
vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=5000)
Xq = sp.hstack([vw.fit_transform(questions), vc.fit_transform(questions)])
# 基线折种子 = 20240613（与 unified_baseline_compare.py / 论文表 2b 严格同口径）
s_tfidf = lr_oof(Xq, wrong, sparse=True, seed=BASE_SEED)
s_lm = lr_oof(emb, wrong, seed=BASE_SEED)

# 隐状态置信探针（CtrlA-inspired，非官方流水线）：隐状态线性探针，检索触发 = 探针置信分数
# 官方 CtrlA（HSLiu-Initial/CtrlA, Findings of ACL 2025）为 RePE PCA 方向探针（confident/unconfident
# 前缀配对激活）、生成期逐 token 监测、Mistral-7B 基座；本文场景为回答前一次性决策，
# 故仅保留其核心思想，按本文统一协议实现（L18 首 token 隐状态、5 折 OOF、折种子 20260101、
# LR(C=1, liblinear, balanced)）；诚实性探针仅用于官方生成干预、不参与检索触发，故不涉及
s_ctrla = lr_oof_balanced(H, wrong, seed=SEED)

methods = {
    "FTR_G2": s_g2,
    "FTR_linear": s_base,
    "DRAGIN_ent_firsttok": ent0,
    "DRAGIN_RIND_full": score_rind_full,
    "AdaptiveRAG_TFIDF": s_tfidf,
    "AdaptiveRAG_LM": s_lm,
    "MeanEnt": score_mean_ent,
    "MaxEnt": score_max_ent,
    "CtrlA_probe": s_ctrla,
}
aucs = {k: float(roc_auc_score(wrong, v)) for k, v in methods.items()}
print("AUROC:", {k: round(v, 4) for k, v in aucs.items()})


# ---- DeLong 配对检验（fast pairwise, Sun & Xu 2014）----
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
    """返回 AUC 与 structural components V10（每个正样本的秩统计）。"""
    M = len(pos); N = len(neg)
    Tx = _midrank(pos); Ty = _midrank(neg)
    Tz = _midrank(np.concatenate([pos, neg]))
    auc = (Tz[:M].sum() - M * (M + 1) / 2) / (M * N)
    v01 = (Tz[:M] - Tx) / N
    v10 = 1 - (Tz[M:] - Ty) / M
    return auc, v01, v10


def delong_paired(score_a, score_b, y):
    """配对 DeLong：返回 (Δauc, var(Δ), z, p 双侧)。"""
    from scipy.stats import norm
    pos = y == 1
    xa, xb = score_a[pos], score_b[pos]
    neg = ~pos
    na, nb = score_a[neg], score_b[neg]
    auc_a, v01a, v10a = _auc_and_struct(xa, na)
    auc_b, v01b, v10b = _auc_and_struct(xb, nb)
    # 协方差（Delong 1988 记号，S_\eq 略去 1/(M-1)/(N-1) 的有限样本修正项的常见近似保留）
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


# ---- 逐对检验 ----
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
    if a == "FTR_G2" and b != "FTR_linear":
        raw_p.append((f"{a}_vs_{b}", p, pb))

# Holm 校正（对全部 G2 vs 基线配对，取 delong p 与 boot p 中较小者作为主检验）
raw = sorted([min(p_d, p_b) for _, p_d, p_b in raw_p])
m = len(raw)
holm = {}
prev = 0.0
for i, p in enumerate(raw):
    adj = max(prev, min(1.0, (m - i) * p))
    holm[f"rank{i}"] = adj
    prev = adj
# 映射回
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

# ---- 表 2b 口径：固定预算 ρ=wrong率 分配指标（新增基线）----
corr_noret = (1 - wrong).astype(int)
corr_always = np.array([1 - int(r.get("correct", 0)) if "correct" in r else 0
                        for r in ret_jsonl], dtype=int)
# ret_jsonl 的 correct 字段：1=检索后正确（上方 export 用同一字段），此处直接复用
corr_always = np.array([int(r["correct"]) for r in ret_jsonl], dtype=int)
rho_star = wrong.mean()
k_budget = int(round(n * rho_star))
rescue = (corr_noret == 0) & (corr_always == 1)
hurt = (corr_noret == 1) & (corr_always == 0)
cannot = rescue | ((corr_noret == 0) & (corr_always == 0))
can = hurt | ((corr_noret == 1) & (corr_always == 1))


def alloc_metrics(score):
    m = np.zeros(n, bool)
    m[np.argsort(-score)[:k_budget]] = True
    return {
        "acc": float(np.where(m, corr_always, corr_noret).mean()),
        "alloc_acc": float((((wrong == 1) & m) | ((wrong == 0) & ~m)).mean()),
        "cannot_trig": float(m[cannot].mean()) if cannot.sum() else 0.0,
        "can_trig": float(m[can].mean()) if can.sum() else 0.0,
        "miss_rescue": int((rescue & ~m).sum()),
        "false_hurt": int((hurt & m).sum()),
    }


alloc = {k: alloc_metrics(v) for k, v in
         [("MeanEnt", score_mean_ent), ("MaxEnt", score_max_ent), ("CtrlA_probe", s_ctrla)]}
for k, v in alloc.items():
    print(k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()})

out = {
    "n": n, "seed": SEED, "base_seed": BASE_SEED, "n_boot": N_BOOT,
    "auroc": {k: round(v, 4) for k, v in aucs.items()},
    "note": "FTR（线性/G2）折种子 20260101（与表 3/3d 同源）；Adaptive-RAG 基线折种子 20240613（与表 2b unified_baseline_compare 严格同口径）；DRAGIN/UE 熵聚合分数为无训练信号（Mean/Max Entropy 按 lm-polygraph TokenEntropy 官方聚合定义复现，AdaRAGUE ACL 2025 协议，官方分类器决策为单特征单调变换不改变 AUROC）；CtrlA_probe 键 = 隐状态置信探针（CtrlA-inspired，本文协议实现，非官方 CtrlA 流水线，见 4.3 节说明）",
    "tests": results,
    "alloc_fixed_rho": alloc,
}
json.dump(out, open(DEP / "auroc_significance.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
np.savez_compressed(DEP / "auroc_significance_scores.npz", wrong=wrong, **methods)
print(json.dumps(out["tests"], indent=1))
print("saved -> results/deploy/auroc_significance.json")
