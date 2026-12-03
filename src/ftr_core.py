"""Two-stage FTR and routing metrics, extracted unchanged from the original implementation."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
SEED=20260101
TAU=0.7

def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))

def fit_stage1(H, y):
    sc = StandardScaler().fit(H)
    clf = LogisticRegression(C=0.03, max_iter=2000, solver="liblinear",
                             class_weight="balanced").fit(sc.transform(H), y)
    return sc, clf

def fit_g2(p1_tr, ent_tr, y_tr, tau=TAU):
    f = {}
    sc = StandardScaler().fit(np.c_[logit(p1_tr), ent_tr])
    f["base"] = LogisticRegression(C=1.0, max_iter=2000, solver="liblinear",
                                   class_weight="balanced").fit(
        sc.transform(np.c_[logit(p1_tr), ent_tr]), y_tr)
    f["base_sc"] = sc
    f["hid_sc"] = StandardScaler().fit(logit(p1_tr).reshape(-1, 1))
    f["ent_sc"] = StandardScaler().fit(ent_tr.reshape(-1, 1))
    sb = f["base"].predict_proba(f["base_sc"].transform(np.c_[logit(p1_tr), ent_tr]))[:, 1]
    f["base_mu"], f["base_sd"] = float(sb.mean()), float(sb.std() + 1e-9)
    f["tau"] = tau
    return f

def g2_scores(p1_te, ent_te, f):
    s_base = f["base"].predict_proba(
        f["base_sc"].transform(np.c_[logit(p1_te), ent_te]))[:, 1]
    z_hid = f["hid_sc"].transform(logit(p1_te).reshape(-1, 1)).ravel()
    z_ent = f["ent_sc"].transform(ent_te.reshape(-1, 1)).ravel()
    w = np.exp(-0.5 * (z_hid / f["tau"]) ** 2)
    zb = (s_base - f["base_mu"]) / f["base_sd"]
    return (1 - w) * zb + w * z_ent, s_base

def oof_twostage(H, ent, y, seed=SEED, tau=TAU):
    """两级管线 5 折 OOF：返回 (s_g2 门控分数, s_base 无门控分数)。"""
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    s_base = np.zeros(len(y))
    s_g2 = np.zeros(len(y))
    for tr, te in skf.split(H, y):
        sc1, c1 = fit_stage1(H[tr], y[tr])
        p1_tr = c1.predict_proba(sc1.transform(H[tr]))[:, 1]
        p1_te = c1.predict_proba(sc1.transform(H[te]))[:, 1]
        f = fit_g2(p1_tr, ent[tr], y[tr], tau=tau)
        s_g2[te], s_base[te] = g2_scores(p1_te, ent[te], f)
    return s_g2, s_base

def alloc(s, wrong, corr_ret, k):
    n = len(wrong)
    order = np.argsort(-np.asarray(s, float))
    mask = np.zeros(n, bool)
    mask[order[:k]] = True
    trig_wrong = int(((wrong == 1) & mask).sum())
    trig_right = int(((wrong == 0) & mask).sum())
    rescued = int(((wrong == 1) & mask & (corr_ret == 1)).sum())
    hurt = int(((wrong == 0) & mask & (corr_ret == 0)).sum())
    missed = int(((wrong == 1) & ~mask & (corr_ret == 1)).sum())
    avoided = int(((wrong == 0) & ~mask & (corr_ret == 0)).sum())
    acc = float(((wrong == 0) & ~mask).sum() + (mask & (corr_ret == 1)).sum()) / n
    always = float((corr_ret == 1).sum()) / n
    assert abs((always - acc) - (missed - avoided) / n) < 1e-9
    n_wrong, n_right = int((wrong == 1).sum()), int((wrong == 0).sum())
    return {"acc": round(acc, 4), "cost_pp": round((always - acc) * 100, 2),
            "alloc_acc": round((trig_wrong + n_right - trig_right) / n, 4),
            "tpr_wrong": round(trig_wrong / n_wrong, 4),
            "tpr_right": round(trig_right / n_right, 4),
            "missed": missed, "hurt": hurt, "rescued": rescued, "avoided": avoided,
            "auroc": round(float(roc_auc_score(wrong, s)), 4)}

def best_op_point(s, wrong, corr_ret):
    """自由检索率最优准确率工作点（0.5–99.5 分位细网格）。"""
    n = len(wrong)
    qs = np.percentile(s, np.linspace(0.5, 99.5, 199))
    best_a, best_m = -1, None
    for t in qs:
        m = s > t
        if m.sum() == 0 or m.sum() == n:
            continue
        acc = np.where(m, corr_ret, 1 - wrong).mean()
        if acc > best_a:
            best_a, best_m = acc, m
    always = corr_ret.mean()
    n_wrong, n_right = int((wrong == 1).sum()), int((wrong == 0).sum())
    return {
        "acc": round(float(best_a), 4), "rho": round(float(best_m.mean()), 4),
        "delta_pp": round(float((best_a - always) * 100), 2),
        "auroc": round(float(roc_auc_score(wrong, s)), 4),
        "alloc_acc": round(float((((wrong == 1) & best_m) | ((wrong == 0) & ~best_m)).sum() / n), 4),
        "tpr_wrong": round(float(((wrong == 1) & best_m).sum() / n_wrong), 4),
        "tpr_right": round(float(((wrong == 0) & best_m).sum() / n_right), 4),
        "missed": int(((wrong == 1) & ~best_m & (corr_ret == 1)).sum()),
        "hurt": int(((wrong == 0) & best_m & (corr_ret == 0)).sum()),
    }

def max_skip_at_pp(s, wrong, corr_ret, pp=0.01):
    """分数降序=触发优先；精度损失 ≤pp 下最大省检索率 = 1 - 第一个 gap≤pp 的触发率。"""
    n = len(wrong)
    order = np.argsort(-s)
    trig_right = np.concatenate([[0], np.cumsum((wrong[order] == 0))])
    trig_ret_right = np.concatenate([[0], np.cumsum((corr_ret[order] == 1))])
    total_right = int((wrong == 0).sum())
    always_acc = float((corr_ret == 1).sum()) / n
    for k in range(n + 1):
        acc = (total_right - trig_right[k] + trig_ret_right[k]) / n
        if always_acc - acc <= pp + 1e-9:
            return round(1.0 - k / n, 4)
    return 0.0