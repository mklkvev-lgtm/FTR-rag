# -*- coding: utf-8 -*-
"""FTR 探针：两级逻辑回归 + G2 门控融合（与论文 4.x 节口径完全一致）。

口径（源域主表系）：
  base = 单级 LR [隐状态 z(tap65 层), 熵 z]，C=1.0，class_weight=balanced，
         5 折 OOF，折种子 seed=20260101
  G2   = s = (1-w)·z_base + w·z_ent
         其中 z_base 取 base LR 的 decision_function（logit 尺度）按训练折标准化，
         z_ent 为训练折标准化熵，w = exp(-0.5·(z_base/τ)²)，τ=0.7（源域选定）
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

SEED = 20260101   # 主表/消融折种子（与论文表 3 同源）
TAU = 0.7         # G2 门控带宽（源域选定，跨模型平台）


def fit_base_lr(H_train, ent_train, wrong_train):
    """在训练折上拟合 base LR：隐状态列标准化 + 熵训练折标准化。"""
    sc_h = StandardScaler().fit(H_train)
    ez = StandardScaler().fit(ent_train.reshape(-1, 1))
    X_tr = np.column_stack([sc_h.transform(H_train), ez.transform(ent_train.reshape(-1, 1)).ravel()])
    clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced").fit(X_tr, wrong_train)
    return clf, sc_h, ez


def _score(clf, sc_h, ez, H, ent, logit_scale):
    X = np.column_stack([sc_h.transform(H), ez.transform(ent.reshape(-1, 1)).ravel()])
    if logit_scale:
        return clf.decision_function(X)
    return clf.predict_proba(X)[:, 1]


def oof_base_g2(H, ent, wrong, seed=SEED, tau=TAU, n_splits=5):
    """5 折 OOF 同时返回 base 概率分数与 G2 融合分数。

    返回 (s_base, s_g2)，顺序与输入题序一致。
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    s_base = np.zeros(len(wrong))
    s_g2 = np.zeros(len(wrong))
    for tr, te in skf.split(H, wrong):
        clf, sc_h, ez = fit_base_lr(H[tr], ent[tr], wrong[tr])
        H_te, ent_te = H[te], ent[te]
        s_base[te] = _score(clf, sc_h, ez, H_te, ent_te, logit_scale=False)
        # G2：z_base 用训练折 decision_function 标准化（logit 尺度）
        d_te = _score(clf, sc_h, ez, H_te, ent_te, logit_scale=True)
        d_tr = _score(clf, sc_h, ez, H[tr], ent[tr], logit_scale=True)
        zb = (d_te - d_tr.mean()) / (d_tr.std() + 1e-9)
        ze = ez.transform(ent_te.reshape(-1, 1)).ravel()
        w = np.exp(-0.5 * (zb / tau) ** 2)
        s_g2[te] = (1 - w) * zb + w * ze
    return s_base, s_g2
