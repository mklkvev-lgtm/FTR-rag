# -*- coding: utf-8 -*-
"""路由评估：top-k 固定预算、自由阈值最优、McNemar 显著性。"""
import numpy as np
from scipy.stats import binomtest


def route_at_topk(score, k, corr_always, corr_noret):
    """按分数取前 k 题触发检索，返回 (acc, 触发掩码)。"""
    order = np.argsort(-score)[:k]
    mask = np.zeros(len(score), dtype=bool)
    mask[order] = True
    return np.where(mask, corr_always, corr_noret).mean(), mask


def route_best_threshold(score, corr_always, corr_noret):
    """在 1% 分位网格上扫阈值，返回 (最优 acc, 对应检索率)。"""
    best_acc, best_rho = 0.0, 0.0
    for t in np.quantile(score, np.arange(0.01, 1.0, 0.01)):
        r = score >= t
        a = np.where(r, corr_always, corr_noret).mean()
        if a > best_acc:
            best_acc, best_rho = a, r.mean()
    return best_acc, best_rho


def route_best_threshold_mask(score, corr_always, corr_noret):
    """同上，但返回最优阈值对应的触发掩码（供 McNemar 配对）。"""
    best_acc, best_mask = 0.0, None
    for t in np.quantile(score, np.arange(0.01, 1.0, 0.01)):
        r = score >= t
        a = np.where(r, corr_always, corr_noret).mean()
        if a > best_acc:
            best_acc, best_mask = a, r
    return best_acc, best_mask


def outcome_mask(mask, corr_always, corr_noret):
    """触发掩码 -> 逐题正确性结果（bool 数组）。"""
    return np.where(mask, corr_always.astype(bool), corr_noret.astype(bool))


def mcnemar_p(out_a, out_b):
    """双侧精确 McNemar：两个 outcome 掩码的不一致对。"""
    b01 = int((out_a & ~out_b).sum())
    b10 = int((~out_a & out_b).sum())
    if b01 + b10 == 0:
        return 1.0
    return float(binomtest(b01, b01 + b10, 0.5).pvalue)
