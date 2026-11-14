"""Adaptive-RAG LM-embedding 升级版对比。

把 Adaptive-RAG 的分类器从 TF-IDF+LR 升级为独立 LM(bge-base-en-v1.5) embedding + LR，
更接近原论文 T5 分类器思想。关键约束：embedding 模型必须独立于 FTR 的 Qwen 隐状态，
否则对比同质化。bge-base-en-v1.5 是 BERT 系，与 Qwen 完全不同源。

对比框架与 rind_ftr_fair_compare.py 完全一致：
  - 相同 2468 题 RetrievalQA
  - 固定 ρ=wrong率 下分配质量（分配准确率/救回/拖累/漏救回/不能能触发率）
  - 自由 ρ 最优 acc
  - FTR 真实 OOF，非硬编码

产物：
  results/gen_positions/qwen7b_noidk_bge_emb.npz  (query embedding 2468×768)
  results/deploy/adaptive_rag_lm_compare.json
"""
import json
import numpy as np
import torch
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
import scipy.sparse as sp
from transformers import AutoTokenizer, AutoModel

ROOT = Path("D:/py_project/GAG/RetrievalQA/results")
GP = ROOT / "gen_positions"
DEP = ROOT / "deploy"
HOT = 20260101
BGE_PATH = "D:/huggingface_cache/models/models--BAAI--bge-base-en-v1.5"

# ---- 加载数据（与 rind_ftr_fair_compare 一致）----
z = np.load(GP / "qwen7b_noidk.npz", allow_pickle=True)
H = z["gen1"][:, 18, :].astype(np.float32)   # tap65 第18层
wrong = z["wrong"].astype(int)
corr_noret = 1 - wrong
n = len(wrong)

zl = np.load(GP / "qwen7b_noidk_logits.npz", allow_pickle=True)
ent0 = zl["entropy"].astype(float)          # 首 token 熵

ret_jsonl = [json.loads(l) for l in open(ROOT / "deploy/always_ret_qwen7b_noidk.jsonl", encoding="utf-8")]
corr_always = np.array([int(r["correct"]) for r in ret_jsonl])
questions = [r["question"] for r in ret_jsonl]

zr = np.load(GP / "qwen7b_noidk_rind_full.npz", allow_pickle=True)
amax = zr["amax"]; ent_seq = zr["ent"]; s_seq = zr["s"]; n_gen = zr["n_gen"]
mask = np.zeros_like(ent_seq, dtype=bool)
for i in range(n):
    mask[i, :n_gen[i]] = True
S_full = ent_seq * amax * s_seq
S_full[~mask] = -1.0
score_rind_full = S_full.max(axis=1)
ent_pad = ent_seq.copy(); ent_pad[~mask] = -1.0
score_ent_max = ent_pad.max(axis=1)
score_ent0 = ent0

# ---- FTR OOF（与 rind_ftr_fair_compare 一致：balanced）----
def ftr_oof(H, ent, wrong):
    sc = StandardScaler().fit(H); Hs = sc.transform(H)
    ez = StandardScaler().fit_transform(ent.reshape(-1, 1)).ravel()
    X = np.column_stack([Hs, ez])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=HOT)
    oof = np.zeros(len(wrong))
    for tr, te in skf.split(X, wrong):
        c = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced").fit(X[tr], wrong[tr])
        oof[te] = c.predict_proba(X[te])[:, 1]
    return oof

score_ftr = ftr_oof(H, ent0, wrong)

# ---- Adaptive-RAG TF-IDF OOF（与 rind_ftr_fair_compare 一致：无 balanced）----
def adaprag_tfidf_oof(questions, wrong):
    vw = TfidfVectorizer(ngram_range=(1, 2), max_features=5000, stop_words="english")
    vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=5000)
    Xq = sp.hstack([vw.fit_transform(questions), vc.fit_transform(questions)])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=HOT)
    oof = np.zeros(len(wrong))
    for tr, te in skf.split(np.zeros(len(wrong)), wrong):
        c = LogisticRegression(C=1.0, max_iter=1000).fit(Xq[tr], wrong[tr])
        oof[te] = c.predict_proba(Xq[te])[:, 1]
    return oof, Xq

score_adaprag_tfidf, Xq_tfidf = adaprag_tfidf_oof(questions, wrong)

# ---- Adaptive-RAG LM(bge) embedding ----
emb_path = GP / "qwen7b_noidk_bge_emb.npz"
if emb_path.exists():
    print(f"加载已有 embedding: {emb_path}")
    emb = np.load(emb_path)["bge_emb"].astype(np.float32)
else:
    print(f"用 bge-base-en-v1.5 encode {n} queries ...")
    tok = AutoTokenizer.from_pretrained(BGE_PATH)
    model = AutoModel.from_pretrained(BGE_PATH)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    print(f"  device={device}  model params={sum(p.numel() for p in model.parameters())/1e6:.1f}M")

    BS = 32
    embs = []
    with torch.no_grad():
        for i in range(0, n, BS):
            batch = questions[i:i+BS]
            inp = tok(batch, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
            out = model(**inp)
            # bge 官方：CLS token + L2 归一化
            cls = out.last_hidden_state[:, 0]
            cls = torch.nn.functional.normalize(cls, p=2, dim=1)
            embs.append(cls.cpu().numpy())
            if (i // BS) % 10 == 0:
                print(f"  {i+BS}/{n}", flush=True)
    emb = np.vstack(embs).astype(np.float32)
    np.savez_compressed(emb_path, bge_emb=emb, questions=np.array(questions))
    print(f"  saved -> {emb_path}  shape={emb.shape}")

print(f"  bge embedding: shape={emb.shape}  dim={emb.shape[1]}")

# ---- Adaptive-RAG LM OOF（与 TFIDF 版 LR 设置一致，公平）----
def adaprag_lm_oof(emb, wrong):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=HOT)
    oof = np.zeros(len(wrong))
    for tr, te in skf.split(emb, wrong):
        c = LogisticRegression(C=1.0, max_iter=1000).fit(emb[tr], wrong[tr])
        oof[te] = c.predict_proba(emb[te])[:, 1]
    return oof

score_adaprag_lm = adaprag_lm_oof(emb, wrong)

# 同时做：bge emb + entropy（看是否 embedding 加生成信号能提升 Adaptive-RAG）
# 但这会引入生成信号，偏离 Adaptive-RAG "query-only" 定位。只作诊断，不作主对比。
score_adaprag_lm_plus_ent = None  # 保留，不进主表

# ---- 评估函数（与 rind_ftr_fair_compare 一致）----
def eval_at_rho(scores, k, wrong, corr_noret, corr_always):
    order = np.argsort(-scores)[:k]
    m = np.zeros(n, dtype=bool); m[order] = True
    acc = np.where(m, corr_always, corr_noret).mean()
    rescue = (corr_noret == 0) & (corr_always == 1)
    hurt = (corr_noret == 1) & (corr_always == 0)
    cannot = rescue | ((corr_noret == 0) & (corr_always == 0))
    can = hurt | ((corr_noret == 1) & (corr_always == 1))
    alloc = (((wrong == 1) & m) | ((wrong == 0) & ~m)).sum() / n
    return {
        "auc": float(roc_auc_score(wrong, scores)),
        "acc": float(acc), "alloc_acc": float(alloc),
        "miss_rescue": int((rescue & ~m).sum()), "false_hurt": int((hurt & m).sum()),
        "cannot_trig": float(m[cannot].mean()) if cannot.sum() else 0,
        "can_trig": float(m[can].mean()) if can.sum() else 0,
    }

rho_star = wrong.mean()
k = int(n * rho_star)
oracle = np.maximum(corr_noret, corr_always).mean()
always_acc = corr_always.mean()

print()
print("=" * 118)
print(f"RetrievalQA  n={n}  wrong率={rho_star:.3f}  noret={corr_noret.mean():.4f}  always={always_acc:.4f}  oracle={oracle:.4f}")
print(f"固定 ρ=wrong率={rho_star:.3f}（k={k}）下分配质量对比")
print("=" * 118)
print(f"{'方法':<30} {'AUROC':>7} {'acc':>7} {'分配准确率':>10} {'不能答触发':>11} {'能答触发':>9} {'漏救回':>6} {'误拖累':>6}")
print("-" * 100)

methods = [
    ("FTR(本文,hidden+ent)", score_ftr),
    ("DRAGIN-RIND完整(ℋ·amax·s)", score_rind_full),
    ("DRAGIN-RIND仅熵(max)", score_ent_max),
    ("DRAGIN-RIND仅熵(首tok)", score_ent0),
    ("Adaptive-RAG(TF-IDF+LR)", score_adaprag_tfidf),
    ("Adaptive-RAG(LM/bge+LR)", score_adaprag_lm),
]
results = {}
for name, sc in methods:
    r = eval_at_rho(sc, k, wrong, corr_noret, corr_always)
    results[name] = r
    print(f"{name:<30} {r['auc']:>7.4f} {r['acc']:>7.4f} {r['alloc_acc']:>10.1%} "
          f"{r['cannot_trig']:>11.1%} {r['can_trig']:>9.1%} {r['miss_rescue']:>6d} {r['false_hurt']:>6d}")

# 自由 ρ 最优 acc
print()
print(f"{'方法':<30} {'AUROC':>7} {'最优acc':>8} {'ρ@最优':>8} {'Δalways':>9}")
print("-" * 70)
for name, sc in methods:
    qs = np.percentile(sc, np.linspace(0.5, 99.5, 199))
    best_acc, best_rho = 0, 0
    for tau in qs:
        m = (sc > tau)
        acc = np.where(m, corr_always, corr_noret).mean()
        if acc > best_acc:
            best_acc, best_rho = acc, m.mean()
    print(f"{name:<30} {roc_auc_score(wrong, sc):>7.4f} {best_acc:>8.4f} {best_rho:>8.3f} {best_acc-always_acc:>+9.4f}")

# 诊断：TF-IDF vs LM 的差异
print()
print("--- Adaptive-RAG TF-IDF vs LM 诊断 ---")
print(f"TF-IDF 维度: {Xq_tfidf.shape[1]}  LM(bge) 维度: {emb.shape[1]}")
print(f"TF-IDF AUROC: {roc_auc_score(wrong, score_adaprag_tfidf):.4f}")
print(f"LM(bge) AUROC: {roc_auc_score(wrong, score_adaprag_lm):.4f}")
print(f"ΔAUROC(LM-TFIDF): {roc_auc_score(wrong, score_adaprag_lm)-roc_auc_score(wrong, score_adaprag_tfidf):+.4f}")
# 两 OOF 相关性
print(f"两 OOF score 相关性: r={np.corrcoef(score_adaprag_tfidf, score_adaprag_lm)[0,1]:.3f}")
# bge emb 与 FTR(hidden) 的正交性诊断
from numpy.linalg import norm
# FTR 的 hidden+ent 特征与 bge emb 的典型相关（简化：看 LR 系数方向）
print(f"bge emb vs FTR-score r={np.corrcoef(emb.mean(axis=1), score_ftr)[0,1]:.3f} (emb均值与FTR分数)")

# 存 json
out = {
    "n": n, "rho_star": float(rho_star), "oracle": float(oracle),
    "always_acc": float(always_acc), "noret_acc": float(corr_noret.mean()),
    "bge_model": "bge-base-en-v1.5 (109.5M, 768d, BERT-based, independent of Qwen)",
    "fixed_rho": {name: r for name, r in results.items()},
    "tfidf_vs_lm": {
        "tfidf_auroc": float(roc_auc_score(wrong, score_adaprag_tfidf)),
        "lm_auroc": float(roc_auc_score(wrong, score_adaprag_lm)),
        "delta": float(roc_auc_score(wrong, score_adaprag_lm) - roc_auc_score(wrong, score_adaprag_tfidf)),
        "oof_corr": float(np.corrcoef(score_adaprag_tfidf, score_adaprag_lm)[0, 1]),
    }
}
with open(DEP / "adaptive_rag_lm_compare.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)
print(f"\nsaved -> {DEP/'adaptive_rag_lm_compare.json'}")
