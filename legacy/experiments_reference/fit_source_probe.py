"""拟合源域（RetrievalQA 2468 题）tap65+ent 部署形态探针并落盘权重。

零样本迁移实验的"源探针"：与 REPORT §7.12 的 tap65+ent 同构的两级管线，
但**在全量源域上拟合**（部署形态：不再 5 折 OOF，而是拟合一版可序列化权重）：

  stage-1  LR(C=0.03) on [gen1[:, 18, :] (3584 维)]   → p1
  stage-2  LR(C=1.0)  on [logit(p1) ; 首步熵]          → 最终分

输出 experiments/nq_transfer/source_probe_qwen7b.npz：
  s1_mean/s1_scale/s1_coef/s1_intercept + s2_mean/s2_scale/s2_coef/s2_intercept
另存源域 5 折 OOF 参考分（对照 REPORT 0.9135，验证拟合口径没漂）。

用法：
    python experiments/nq_transfer/fit_source_probe.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TAP_LAYER = 18          # 0.65 × 28 ≈ 18（7B，29 项 hidden_states 元组）
C1, C2 = 0.03, 1.0      # 与 src.probe_positions._fit_pred / src.tap_ent.stack 一致
SEED = 20240613         # 与 src.ftr_pareto.SEED 对齐（仅 OOF 参考用）


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def load_source() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = np.load(ROOT / "results/gen_positions/qwen7b_noidk.npz")
    lb = np.load(ROOT / "results/gen_positions/qwen7b_noidk_labels.npz")
    ent = np.load(ROOT / "results/gen_positions/qwen7b_noidk_logits.npz")["entropy"]
    H = z["gen1"][:, TAP_LAYER, :].astype(np.float32)
    y = lb["wrong_strict"].astype(int)
    return H, ent.astype(np.float32), y


def fit_stage1(X: np.ndarray, y: np.ndarray):
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=C1, max_iter=2000, solver="liblinear",
                             class_weight="balanced").fit(sc.transform(X), y)
    return sc, clf


def fit_stage2(s: np.ndarray, ent: np.ndarray, y: np.ndarray):
    X = np.c_[logit(s), ent]
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=C2, max_iter=2000, solver="liblinear",
                             class_weight="balanced").fit(sc.transform(X), y)
    return sc, clf


def apply_probe(H, ent, s1, s2) -> np.ndarray:
    p1 = s1[1].predict_proba(s1[0].transform(H))[:, 1]
    X2 = np.c_[logit(p1), ent]
    return s2[1].predict_proba(s2[0].transform(X2))[:, 1]


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    from src.probe_positions import auroc as _a
    return _a(y, s)


def main() -> None:
    H, ent, y = load_source()
    print(f"source: n={len(y)} D={H.shape[1]} wrong={y.mean():.4f}")

    # ---- 源域 5 折 OOF 参考（验证口径 ≈ REPORT 0.9135）----
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.zeros(len(y))
    for tr, te in skf.split(H, y):
        s1 = fit_stage1(H[tr], y[tr])
        p1_tr = s1[1].predict_proba(s1[0].transform(H[tr]))[:, 1]
        p1_te = s1[1].predict_proba(s1[0].transform(H[te]))[:, 1]
        s2 = fit_stage2(p1_tr, ent[tr], y[tr])
        X2 = np.c_[logit(p1_te), ent[te]]
        oof[te] = s2[1].predict_proba(s2[0].transform(X2))[:, 1]
    oof_auroc = auroc(y, oof)
    print(f"source OOF AUROC (tap65+ent): {oof_auroc:.4f}  (REPORT 参考 0.9135)")

    # ---- 部署形态：全量拟合并落盘 ----
    s1 = fit_stage1(H, y)
    p1 = s1[1].predict_proba(s1[0].transform(H))[:, 1]
    s2 = fit_stage2(p1, ent, y)
    in_sample = apply_probe(H, ent, s1, s2)
    print(f"source in-sample AUROC: {auroc(y, in_sample):.4f}")

    out = {
        "meta": {"tap_layer": TAP_LAYER, "n_source": int(len(y)),
                 "wrong_rate": float(y.mean()),
                 "oof_auroc": float(oof_auroc),
                 "in_sample_auroc": float(auroc(y, in_sample)),
                 "C1": C1, "C2": C2},
        "s1_mean": s1[0].mean_.astype(np.float32),
        "s1_scale": s1[0].scale_.astype(np.float32),
        "s1_coef": s1[1].coef_[0].astype(np.float32),
        "s1_intercept": np.float32(s1[1].intercept_[0]),
        "s2_mean": s2[0].mean_.astype(np.float32),
        "s2_scale": s2[0].scale_.astype(np.float32),
        "s2_coef": s2[1].coef_[0].astype(np.float32),
        "s2_intercept": np.float32(s2[1].intercept_[0]),
    }
    p = HERE / "source_probe_qwen7b.npz"
    np.savez_compressed(p, **out)
    (HERE / "source_probe_meta.json").write_text(
        json.dumps(out["meta"], indent=2), encoding="utf-8")
    print(f"saved -> {p}")


if __name__ == "__main__":
    main()
