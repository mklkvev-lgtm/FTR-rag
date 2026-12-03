"""部署口径（两级管线 + G2 门控）一键复现：论文表 2 FTR 行 / 表 3 / 表 4。

论文定稿部署口径（设计 B，与原始工程 experiments/nq_transfer/twostage_full_recalc.py 同实现）：
  Stage-1: LR(C=0.03, liblinear, balanced) on L18 隐状态 → p1
  Stage-2: LR(C=1.0, liblinear, balanced) on [logit p1, 熵] → s_base（两级无门控）
  G2 门控: z_hid = 标准化 logit(p1)，w = exp(-0.5 (z_hid/0.7)^2)，
           s = (1-w)·z_base + w·z_ent
  5 折 OOF，seed=20260101；TriviaQA 为 Clean+去重 1144 题口径

复现目标（全部纯 CPU，约 3~5 分钟）：
  表 2  FTR 行：自由检索率最优工作点 acc 0.627 @ 检索率 78.5%，+0.53pp，AUROC 0.896
  表 3  五数据集 FTR@ρ*（acc / Acc.Cost / 分配准确率 / Miss-FalseTrg / AUROC）
  表 4  FTR 列：精度损失 ≤1pp 约束下最大省检索率（44.2% / 7.6% / 3.7% / 19.5% / 36.1%）

与论文存档逐项核对（data/paper_results/）：
  tables_twostage_update.json（表 2 FTR 行 + 表 3）、
  deployable_skip_twostage.json（表 4 FTR-G2-ft 列）、
  dragin_rind.json（表 2 DRAGIN 行，基线存档锚点）

用法: python src/run_twostage_table.py
"""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data"
SEED = 20260101
TAU = 0.7

# 域 -> (特征 npz, 始终检索答案 rr5, TriviaQA Clean 掩码)
DOMAINS = {
    "source":   ("retrievalqa_qwen7b.npz", "always_ret_retrievalqa.jsonl", None),
    "nq":       ("nq_qwen7b.npz",          "always_ret_qwen7b_nq_rr5.jsonl", None),
    "squad":    ("squad_qwen7b.npz",       "always_ret_qwen7b_squad_rr5.jsonl", None),
    "hotpot":   ("hotpot_qwen7b.npz",      "always_ret_qwen7b_hotpot_rr5.jsonl", None),
    "triviaqa": ("triviaqa_qwen7b.npz",    "always_ret_qwen7b_triviaqa_rr5.jsonl",
                 "triviaqa_clean_mask.json"),
}
DISPLAY = {"source": "RetrievalQA", "nq": "Natural Questions", "squad": "SQuAD v2",
           "hotpot": "HotpotQA", "triviaqa": "TriviaQA"}


# ---------- 两级管线（与 twostage_full_recalc.py 逐行一致） ----------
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


# ---------- 指标（与原始实现一致） ----------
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


# ---------- 数据加载（包内路径） ----------
def load_features(name):
    z = np.load(DATA / "features" / DOMAINS[name][0], allow_pickle=True)
    H = z["H"].astype(np.float32) if "H" in z.files else z["gen1_L18"].astype(np.float32)
    ent = z["entropy"].astype(np.float32)
    wrong = z["wrong"].astype(int)
    if DOMAINS[name][2]:
        idx = json.load(open(DATA / "answers" / DOMAINS[name][2], encoding="utf-8"))
        H, ent, wrong = H[idx], ent[idx], wrong[idx]
    return H, ent, wrong


def load_corr_ret(name, n_expected):
    path = DATA / "answers" / DOMAINS[name][1]
    corr = np.array([int(json.loads(l)["correct"])
                     for l in open(path, encoding="utf-8")], int)
    if DOMAINS[name][2]:
        idx = json.load(open(DATA / "answers" / DOMAINS[name][2], encoding="utf-8"))
        corr = corr[idx]
    assert len(corr) == n_expected, f"{name}: corr_ret {len(corr)} != features {n_expected}"
    return corr


# ---------- 主流程 ----------
def main():
    out = {}
    n_anchor, n_ok = 0, 0

    def anchor(label, got, ref, tol=5e-4):
        nonlocal n_anchor, n_ok
        n_anchor += 1
        ok = abs(float(got) - float(ref)) <= tol
        n_ok += int(ok)
        print(f"  [{'OK' if ok else 'MISMATCH'}] {label}: 复现={got} 存档={ref}")

    tw = json.load(open(DATA / "paper_results" / "tables_twostage_update.json", encoding="utf-8"))
    dep = json.load(open(DATA / "paper_results" / "deployable_skip_twostage.json", encoding="utf-8"))
    dr = json.load(open(DATA / "paper_results" / "dragin_rind.json", encoding="utf-8"))

    for name in DOMAINS:
        H, ent, wrong = load_features(name)
        corr_ret = load_corr_ret(name, len(wrong))
        n = len(wrong)
        rho_star = float(wrong.mean())
        k = int(round(n * rho_star))
        s_g2, _ = oof_twostage(H, ent, wrong)

        # 表 3：固定预算 FTR@ρ*
        ftr = alloc(s_g2, wrong, corr_ret, k)
        ref3 = tw[name]["ftr"]
        print(f"[{DISPLAY[name]}] n={n} ρ*={rho_star:.1%}")
        for key in ["acc", "cost_pp", "alloc_acc", "missed", "hurt", "auroc"]:
            anchor(f"表3 {DISPLAY[name]} {key}", ftr[key], ref3[key], tol=1e-9 if key in ("missed", "hurt") else 5e-4)

        # 表 4：≤1pp 安全省检索率（FTR-G2-ft）
        skip = max_skip_at_pp(s_g2, wrong, corr_ret)
        anchor(f"表4 {DISPLAY[name]} skip@1pp", skip,
               dep[name]["methods"]["FTR-G2-ft"]["skip_at_1pp"])
        out[name] = {"n": n, "rho_star": round(rho_star, 4), "ftr_fixed_rho": ftr,
                     "skip_at_1pp": skip}

        # 表 2：仅源域自由工作点
        if name == "source":
            op = best_op_point(s_g2, wrong, corr_ret)
            reff = tw["source"]["free_op"]["ftr"]
            print("[表2 FTR 行（自由工作点）]")
            for key in ["acc", "rho", "delta_pp", "auroc"]:
                anchor(f"表2 FTR {key}", op[key], reff[key])
            out["source"]["free_op"] = op
            # 表 2 DRAGIN 行：基线存档锚点（熵阈值 0.05 原方法工作点）
            best = dr["best"]
            anchor("表2 DRAGIN 触发率", best["rho"], 0.8509)
            anchor("表2 DRAGIN acc", best["acc"], 0.6179)

    print(f"\n==== {n_ok}/{n_anchor} 项锚点一致 ===="
          if n_ok == n_anchor else f"\n==== {n_ok}/{n_anchor} 项一致，存在差异！ ====")

    out_path = ROOT / "results" / "twostage_tables_reproduced.json"
    out_path.parent.mkdir(exist_ok=True)
    json.dump(out, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"输出 -> {out_path}")


if __name__ == "__main__":
    main()
