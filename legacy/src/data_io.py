# -*- coding: utf-8 -*-
"""数据与特征加载（FTR 复现包）。

目录约定（包根为 FTR-rag/）：
  data/features/<name>.npz      紧凑特征（H / entropy / wrong / layer）
  data/answers/always_ret_<dataset>.jsonl  始终检索路径逐题正确性
  data/baselines/               基线决策（TAARE）与错误案例存档
"""
import json
from pathlib import Path

import numpy as np

PKG_ROOT = Path(__file__).resolve().parent.parent

# 论文四数据集 + 跨模型对照：数据集名 -> (特征文件, 答案文件)
DATASETS = {
    "RetrievalQA": ("retrievalqa_qwen7b.npz", "always_ret_retrievalqa.jsonl"),
    "NQ":          ("nq_qwen7b.npz",          "always_ret_nq.jsonl"),
    "HotpotQA":    ("hotpot_qwen7b.npz",      "always_ret_hotpot.jsonl"),
    "SQuAD":       ("squad_qwen7b.npz",       "always_ret_squad.jsonl"),
}
CROSS_MODEL = {"HotpotQA-Llama8B": ("hotpot_llama8b.npz", "always_ret_hotpot.jsonl")}


def load_features(name, feat_dir=None):
    """加载一个数据集的紧凑特征，返回 (H float32, entropy float64, wrong int64)。"""
    feat_dir = Path(feat_dir) if feat_dir else PKG_ROOT / "data" / "features"
    z = np.load(feat_dir / name, allow_pickle=True)
    return z["H"].astype(np.float32), z["entropy"].astype(np.float64), z["wrong"].astype(np.int64)


def load_always_correct(dataset, answers_dir=None):
    """始终检索路径逐题正确性（0/1 数组，与特征按题序对齐）。"""
    answers_dir = Path(answers_dir) if answers_dir else PKG_ROOT / "data" / "answers"
    path = answers_dir / f"always_ret_{dataset}.jsonl"
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    return np.array([int(r["correct"]) for r in rows], dtype=np.int64)


def load_taare_mask(dataset="retrievalqa", baselines_dir=None):
    """TAARE 基线路由决策掩码（按题序对齐，n=2468 已校验）。"""
    baselines_dir = Path(baselines_dir) if baselines_dir else PKG_ROOT / "data" / "baselines"
    rows = [json.loads(line) for line in
            open(baselines_dir / f"taare_qwen7b{'_' + dataset if dataset != 'retrievalqa' else ''}_decisions.jsonl",
                 encoding="utf-8")]
    return np.array([int(r["decision"]) for r in rows], dtype=bool)
