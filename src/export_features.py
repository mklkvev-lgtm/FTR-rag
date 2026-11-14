# -*- coding: utf-8 -*-
"""从原始工程的大体积特征缓存（results/gen_positions/*.npz，单个 0.9~2.2 GB）
导出 FTR 论文直接使用的紧凑特征（每个数据集约 10~20 MB）。

论文（论文中间稿撰写_v2.12.docx）路由实验只用到三类信号：
  1. 生成首 token 第 65% 深度层隐状态（tap65 规则：Qwen2.5-7B 29 层取 L18、
     Llama-3.1-8B 33 层取 L20）；
  2. prefill 末位标准化输出熵（*_logits.npz 的 entropy）；
  3. 直接回答正确性标签 wrong（判定口径：--no-idk 强制回答 + 归一化子串匹配）。

用法（在 FTR-rag 目录下）：
  python src/export_features.py --repo D:/py_project/GAG/RetrievalQA

输出 data/features/<dataset>_<model>.npz，键：
  H       (n, d)  float16  tap65 层隐状态（已按层切片）
  entropy (n,)    float64  prefill 末位标准化熵
  wrong   (n,)    int64    直接回答错误标签（1=错，0=对）
  layer   ()      int      所取层号（调试追溯用）
"""
import argparse
from pathlib import Path

import numpy as np

# (输出名, 特征npz标签, 隐状态键, 层号或None表示已切片, logits标签)
DATASETS = [
    ("retrievalqa_qwen7b", "qwen7b_noidk",        "gen1",     18,   "qwen7b_noidk_logits"),
    ("nq_qwen7b",          "qwen7b_nq",           "gen1",     18,   "qwen7b_nq_logits"),
    ("hotpot_qwen7b",      "qwen7b_hotpot",       "gen1",     18,   "qwen7b_hotpot_logits"),
    ("squad_qwen7b",       "qwen7b_squad",        "gen1_L18", None, "qwen7b_squad_logits"),
    ("hotpot_llama8b",     "qwen7b_hotpot_llama", "gen1",     20,   "qwen7b_hotpot_llama_logits"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="D:/py_project/GAG/RetrievalQA",
                    help="原始工程根目录（含 results/gen_positions）")
    ap.add_argument("--out", default=None, help="输出目录，默认 <包根>/data/features")
    args = ap.parse_args()

    gp = Path(args.repo) / "results" / "gen_positions"
    out_dir = Path(args.out) if args.out else Path(__file__).resolve().parent.parent / "data" / "features"
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, feat_tag, key, layer, logits_tag in DATASETS:
        z = np.load(gp / f"{feat_tag}.npz", allow_pickle=True)
        H = z[key][:, layer, :].astype(np.float16) if layer is not None else z[key].astype(np.float16)
        wrong = z["wrong"].astype(np.int64)
        zl = np.load(gp / f"{logits_tag}.npz", allow_pickle=True)
        ent = zl["entropy"].astype(np.float64)
        assert len(H) == len(wrong) == len(ent), f"{name}: 长度不一致"
        np.savez_compressed(out_dir / f"{name}.npz",
                            H=H, entropy=ent, wrong=wrong,
                            layer=np.int64(layer if layer is not None else 18))
        print(f"{name}: n={len(H)}, d={H.shape[1]}, layer={layer}, "
              f"wrong_rate={wrong.mean():.4f} -> {out_dir / (name + '.npz')}")


if __name__ == "__main__":
    main()
