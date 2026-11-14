# -*- coding: utf-8 -*-
"""对比基线（论文表 2 / 2b / 2b† 的 CPU 可复现实现）。

六个基线 + FTR 两级管线，与论文口径逐一对齐：

  FTR 两级管线   stage-1 LR(C=0.03, liblinear, balanced) on StandardScaler(隐状态)
                 → stage-2 LR(C=1.0, liblinear, balanced) on StandardScaler([logit(p1), 熵])
                 5 折 OOF，折种子 20240613（与 fit_source_probe.py 一致）
  TAARE          LLM few-shot prompt 自判（[Yes]/[No]）；决策由 GPU 推理产出，
                 本包携带决策缓存 data/baselines/taare_qwen7b_decisions.jsonl，
                 此处做 CPU 侧评估（acc / Δ / McNemar）
  DRAGIN-RIND    无学习熵阈值（首 token / 全生成 max / 完整三信号 ℋ·amax·s）
  Adaptive-RAG   问题文本分类器：TF-IDF(1-2gram + char_wb 2-5gram)+LR(C=1.0, 非均衡)
                 与 LM/bge-base-en-v1.5 embedding(缓存)+LR 两个版本，5 折 OOF
  Self-RAG†      判据概率 p_R/(p_R+p_N) 为路由分数（n=1271 原生子集，独立口径），
                 缓存 data/baselines/selfrag_*.jsonl，CPU 计算分配质量
"""
import json
import re
import string
from collections import Counter
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

SEED_BASELINE = 20240613   # fit_source_probe / unified_baseline_compare 折种子
SEED_MAIN = 20260101       # 主表折种子


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


# ---------------------------------------------------------------- FTR 两级管线
def ftr_two_stage_oof(H, ent, y, seed=SEED_BASELINE):
    """论文表 2b 的 FTR 口径（与 fit_source_probe.py 完全一致的两级管线 OOF 分数）。"""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    for tr, te in skf.split(H, y):
        sc1 = StandardScaler().fit(H[tr])
        c1 = LogisticRegression(C=0.03, max_iter=2000, solver="liblinear",
                                class_weight="balanced").fit(sc1.transform(H[tr]), y[tr])
        p1_tr = c1.predict_proba(sc1.transform(H[tr]))[:, 1]
        p1_te = c1.predict_proba(sc1.transform(H[te]))[:, 1]
        X2_tr = np.c_[_logit(p1_tr), ent[tr]]
        X2_te = np.c_[_logit(p1_te), ent[te]]
        sc2 = StandardScaler().fit(X2_tr)
        c2 = LogisticRegression(C=1.0, max_iter=2000, solver="liblinear",
                                class_weight="balanced").fit(sc2.transform(X2_tr), y[tr])
        oof[te] = c2.predict_proba(sc2.transform(X2_te))[:, 1]
    return oof


# ---------------------------------------------------------------- Adaptive-RAG
def lr_oof_nonbalanced(X, y, sparse=False, seed=SEED_BASELINE):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    for tr, te in skf.split(np.zeros(len(y)) if sparse else X, y):
        c = LogisticRegression(C=1.0, max_iter=1000).fit(X[tr], y[tr])
        oof[te] = c.predict_proba(X[te])[:, 1]
    return oof


def adaptive_rag_tfidf(questions, y, seed=SEED_BASELINE):
    """Adaptive-RAG TF-IDF 版：词级 1-2gram + 字符 char_wb 2-5gram，各 5000 维拼接。"""
    vw = TfidfVectorizer(ngram_range=(1, 2), max_features=5000, stop_words="english")
    vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=5000)
    Xq = sp.hstack([vw.fit_transform(questions), vc.fit_transform(questions)])
    return lr_oof_nonbalanced(Xq, y, sparse=True, seed=seed)


def adaptive_rag_lm(bge_emb, y, seed=SEED_BASELINE):
    """Adaptive-RAG LM 版：独立 bge-base-en-v1.5 query embedding（缓存）+ LR。"""
    return lr_oof_nonbalanced(bge_emb.astype(np.float32), y, seed=seed)


# ---------------------------------------------------------------- DRAGIN-RIND
def dragin_ent_firsttok(ent):
    """仅熵（首 token）：score = 首 token 熵（表 2d 中 AUROC 0.813 的主对比口径）。"""
    return np.asarray(ent, dtype=float)


def dragin_ent_max(ent_seq, n_gen):
    """仅熵（max 生成）：全生成序列逐 token 熵的最大值。"""
    ent_pad = np.asarray(ent_seq, dtype=float).copy()
    mask = _gen_mask(ent_pad.shape, n_gen)
    ent_pad[~mask] = -1.0
    return ent_pad.max(axis=1)


def dragin_rind_full(ent_seq, amax, s_seq, n_gen):
    """完整三信号：score = max_t(ℋ_t · amax_t · s_t)，仅在生成长度内有效。

    存档口径提示：完整三信号在主基准上 AUROC 仅 0.593（对基线有利），
    论文主表采用对其更强的首 token 熵口径，完整版入表 2b 佐证。
    """
    S = np.asarray(ent_seq, dtype=float) * np.asarray(amax, dtype=float) * np.asarray(s_seq, dtype=float)
    mask = _gen_mask(S.shape, n_gen)
    S[~mask] = -1.0
    return S.max(axis=1)


def _gen_mask(shape, n_gen):
    mask = np.zeros(shape, dtype=bool)
    for i in range(shape[0]):
        mask[i, :int(n_gen[i])] = True
    return mask


# ---------------------------------------------------------------- Self-RAG†
def _normalize_answer(text):
    text = (text or "").lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    return " ".join(text.split())


def _match(prediction, ground_truths):
    """宽松子串匹配（论文主指标 match；保留上游 normalize 空串恒真现状以复现数字）。"""
    norm_pred = _normalize_answer(prediction)
    for truth in ground_truths:
        if _normalize_answer(truth) in norm_pred:
            return 1
    return 0


def _selfrag_postprocess(text):
    control = ["[No Retrieval]", "[Retrieval]", "[Irrelevant]", "[Relevant]",
               "[Fully supported]", "[Partially supported]", "[No support / Contradictory]",
               "<paragraph>", "</paragraph>", "[Utility:1]", "[Utility:2]",
               "[Utility:3]", "[Utility:4]", "[Utility:5]", "</s>", "\n", "<|endoftext|>"]
    answer = text or ""
    for token in control:
        answer = answer.replace(token, " ")
    return " ".join(re.split(r"(?<=[.?!])\s*", answer)).strip()


def selfrag_alloc_quality(predictions_path, probs_path):
    """表 2b† Self-RAG 分配质量（n=1271 原生子集，标签=其原生生成器两路答案 match）。

    返回 dict：sanity（τ=0.1 应复现 91.4%/29.4%）、AUROC、ρ 匹配 0.543 工作点指标。
    """
    rows = [json.loads(l) for l in open(predictions_path, encoding="utf-8")]
    probs = {json.loads(l)["question_id"]: json.loads(l)["score_norm"]
             for l in open(probs_path, encoding="utf-8")}
    n = len(rows)
    score = np.array([probs[r["question_id"]] for r in rows], dtype=float)
    corr_nr = np.array([_match(_selfrag_postprocess(r["answer_nr"]), r["ground_truth"] or [])
                        for r in rows], dtype=int)
    corr_ret = np.array([_match(_selfrag_postprocess(r["answer_ret"]), r["ground_truth"] or [])
                         for r in rows], dtype=int)
    wrong = 1 - corr_nr
    rescue = (corr_nr == 0) & (corr_ret == 1)
    hurt = (corr_nr == 1) & (corr_ret == 0)

    m01 = score > 0.1
    sanity = {"tau_0.1_rho": round(float(m01.mean()), 4),
              "tau_0.1_acc": round(float(np.where(m01, corr_ret, corr_nr).mean()), 4)}

    k543 = int(round(n * 0.543))
    m543 = np.zeros(n, dtype=bool)
    m543[np.argsort(-score)[:k543]] = True

    alloc = (((wrong == 1) & m543) | ((wrong == 0) & ~m543)).sum() / n
    return {
        "n": n, "wrong_rate": round(float(wrong.mean()), 4),
        "auroc": round(float(roc_auc_score(wrong, score)), 4),
        "at_rho_0.543": {
            "alloc_acc": round(float(alloc), 4),
            "rate_cannot": round(float(m543[wrong == 1].mean()), 4),
            "rate_can": round(float(m543[wrong == 0].mean()), 4),
            "miss_rescue": int((rescue & ~m543).sum()),
            "false_hurt": int((hurt & m543).sum()),
        },
        "sanity_tau_0.1": sanity,
    }


# ---------------------------------------------------------------- 路由评估
def eval_fixed_rho(score, k, wrong, corr_noret, corr_always):
    """固定 ρ 预算（top-k）分配质量：acc / 分配准确率 / 触发率 / 漏救回 / 误拖累。"""
    order = np.argsort(-score)[:k]
    m = np.zeros(len(wrong), dtype=bool)
    m[order] = True
    acc = np.where(m, corr_always, corr_noret).mean()
    rescue = (corr_noret == 0) & (corr_always == 1)
    hurt = (corr_noret == 1) & (corr_always == 0)
    cannot = rescue | ((corr_noret == 0) & (corr_always == 0))
    can = hurt | ((corr_noret == 1) & (corr_always == 1))
    alloc = (((wrong == 1) & m) | ((wrong == 0) & ~m)).sum() / len(wrong)
    return {
        "acc": round(float(acc), 4),
        "alloc_acc": round(float(alloc), 4),
        "miss_rescue": int((rescue & ~m).sum()),
        "false_hurt": int((hurt & m).sum()),
        "cannot_trig": round(float(m[cannot].mean()), 4) if cannot.sum() else 0.0,
        "can_trig": round(float(m[can].mean()), 4) if can.sum() else 0.0,
        "auroc": round(float(roc_auc_score(wrong, score)), 4),
    }


def best_acc_free(score, corr_noret, corr_always):
    """自由 ρ 最优 acc（0.5~99.5 分位 199 点网格，与论文表 2 口径一致）。"""
    qs = np.percentile(score, np.linspace(0.5, 99.5, 199))
    best_a, best_r = 0.0, 0.0
    for t in qs:
        m = score > t
        if m.sum() == 0 or m.sum() == len(m):
            continue
        acc = np.where(m, corr_always, corr_noret).mean()
        if acc > best_a:
            best_a, best_r = acc, m.mean()
    return best_a, best_r
