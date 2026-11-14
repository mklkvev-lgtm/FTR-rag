# -*- coding: utf-8 -*-
"""CPU 一键复现：论文表 2 / 表 3 / 表 3d / 表 6 核心数字（G2 门控管线）。

流程（全部 CPU，约 2~5 分钟）：
  1. 加载紧凑特征 + 始终检索答案缓存；
  2. 5 折 OOF 训练 base LR 探针与 G2 门控融合（src/ftr_probe.py）；
  3. 在 ρ* 预算（top-k，k = n·直接答错率）与自由最优阈值两种口径下路由评估；
  4. 源域补充表 2 显著性：G2 vs 始终检索 / TAARE / DRAGIN-RIND（精确 McNemar）；
  5. 跨模型：Qwen7B 探针熵信号零样本迁移 Llama8B（表 6 参照）。

输出 results/main_table_g2_reproduced.json，并与 data/paper_results/main_table_g2.json
逐项核对锚点。

用法（在 FTR-rag 目录下）：
  python src/run_main_table.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_io import PKG_ROOT, DATASETS, CROSS_MODEL, load_features, load_always_correct, load_taare_mask
from ftr_probe import oof_base_g2
from routing import (route_at_topk, route_best_threshold, route_best_threshold_mask,
                     outcome_mask, mcnemar_p)

DRAGIN_TAU = 0.05   # DRAGIN-RIND 首 token 熵触发阈值（论文表 2 口径）


def eval_dataset(name, feat_file, answer_file):
    H, ent, wrong = load_features(feat_file)
    corr_always = load_always_correct(answer_file.rsplit("_", 1)[-1].replace(".jsonl", "")
                                      if False else answer_file.replace(".jsonl", "").replace("always_ret_", ""))
    corr_noret = 1 - wrong
    n = len(wrong)
    s_base, s_g2 = oof_base_g2(H, ent, wrong)
    always_acc = corr_always.mean()
    rho_star = wrong.mean()
    k = int(n * rho_star)
    res = {"n": n, "wrong_rate": round(float(rho_star), 4),
           "always_acc": round(float(always_acc), 4)}
    rescue = (corr_noret == 0) & (corr_always == 1)
    hurt = (corr_noret == 1) & (corr_always == 0)
    for tag, s in [("FTR", s_base), ("FTR_G2", s_g2)]:
        auc = roc_auc_score(wrong, s)
        acc, mask = route_at_topk(s, k, corr_always, corr_noret)
        alloc = (((wrong == 1) & mask) | ((wrong == 0) & ~mask)).sum() / n
        bacc, brho = route_best_threshold(s, corr_always, corr_noret)
        res[tag] = {
            "auroc": round(float(auc), 4),
            "acc_at_rho": round(float(acc), 4),
            "cost_pp": round(float((always_acc - acc) * 100), 2),
            "alloc_acc": round(float(alloc), 4),
            "miss_rescue": int((rescue & ~mask).sum()),
            "false_hurt": int((hurt & mask).sum()),
            "best_acc": round(float(bacc), 4),
            "best_rho": round(float(brho), 4),
            "best_delta_pp": round(float((bacc - always_acc) * 100), 2),
        }
    return res, dict(H=H, ent=ent, wrong=wrong, corr_always=corr_always,
                     corr_noret=corr_noret, s_g2=s_g2, s_base=s_base)


def main():
    out = {}
    cache = {}
    for name, (feat_file, answer_file) in DATASETS.items():
        res, ctx = eval_dataset(name, feat_file, answer_file)
        out[name] = res
        cache[name] = ctx
        print(json.dumps({name: res}, ensure_ascii=False))

    # ---- 表 2 显著性（仅源域 RetrievalQA）----
    ctx = cache["RetrievalQA"]
    n = len(ctx["wrong"])
    corr_always, corr_noret = ctx["corr_always"], ctx["corr_noret"]
    always_acc = corr_always.mean()
    _, best_mask = route_best_threshold_mask(ctx["s_g2"], corr_always, corr_noret)
    g2_out = outcome_mask(best_mask, corr_always, corr_noret)
    taare_mask = load_taare_mask("retrievalqa")
    ent_src = ctx["ent"]
    dragin_mask = ent_src > DRAGIN_TAU
    print(f"check dragin rho={dragin_mask.mean():.4f} (expect 0.8509), "
          f"taare rho={taare_mask.mean():.4f} (expect 0.405)")
    always_out = outcome_mask(np.ones(n, dtype=bool), corr_always, corr_noret)
    out["mcnemar_source"] = {
        "g2_vs_always": {"delta_pp": round((g2_out.mean() - always_acc) * 100, 2),
                         "p": round(mcnemar_p(g2_out, always_out), 4)},
        "g2_vs_taare": {"delta_pp": round((g2_out.mean()
                                           - outcome_mask(taare_mask, corr_always, corr_noret).mean()) * 100, 2),
                        "p": round(mcnemar_p(g2_out, outcome_mask(taare_mask, corr_always, corr_noret)), 6)},
        "g2_vs_dragin": {"delta_pp": round((g2_out.mean()
                                            - outcome_mask(dragin_mask, corr_always, corr_noret).mean()) * 100, 2),
                         "p": round(mcnemar_p(g2_out, outcome_mask(dragin_mask, corr_always, corr_noret)), 4)},
    }

    # ---- 表 6 参照：Qwen2.5-7B -> Llama-3.1-8B（HotpotQA）----
    # 口径 1（论文推荐部署方式）：仅熵零样本迁移——熵是标量信号，维度无关，
    #   用 Qwen 熵训练的一维 LR 直接给 Llama 熵评分（论文表 6：0.748 ≈ 域内 0.747）。
    # 口径 2：Llama 域内重训（5 折 OOF，tap65 层位规则迁移 L18->L20 + 熵）。
    # 注：隐状态探针权重不可直接零样本迁移（3584 维 vs 4096 维，表示空间不对齐），
    #     这正是论文"跨模型用熵零样本迁移、可行时再 few-shot 重训隐状态分支"主张的依据。
    src = cache["HotpotQA"]
    tgt_H, tgt_ent, tgt_wrong = load_features("hotpot_llama8b.npz")
    from sklearn.linear_model import LogisticRegression
    from ftr_probe import oof_base_g2
    # 口径 1：熵零样本迁移（Qwen 1 维 LR -> Llama 熵）
    ent_clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced").fit(
        src["ent"].reshape(-1, 1), src["wrong"])
    auc_ent_zeroshot = roc_auc_score(tgt_wrong, ent_clf.predict_proba(tgt_ent.reshape(-1, 1))[:, 1])
    # 口径 2：Llama 域内 5 折 OOF 重训（隐状态 L20 + 熵）
    _, s_llama = oof_base_g2(tgt_H, tgt_ent, tgt_wrong)
    auc_llama_indomain = roc_auc_score(tgt_wrong, s_llama)
    auc_ent_indomain = roc_auc_score(tgt_wrong, tgt_ent)
    out["cross_model_hotpot"] = {
        "llama8b_entropy_zero_shot_auroc": round(float(auc_ent_zeroshot), 4),
        "llama8b_entropy_indomain_auroc": round(float(auc_ent_indomain), 4),
        "llama8b_hidden_indomain_oof_auroc": round(float(auc_llama_indomain), 4),
        "note": ("熵零样本迁移几乎无损（zero-shot ≈ in-domain）；隐状态权重不可跨模型直接迁移"
                 "（3584 维 vs 4096 维），需层位规则迁移（L18->L20）+ 目标域重训"),
    }
    print(json.dumps(out["mcnemar_source"], ensure_ascii=False))
    print(json.dumps(out["cross_model_hotpot"], ensure_ascii=False))

    out_dir = PKG_ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    json.dump(out, open(out_dir / "main_table_g2_reproduced.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("saved -> results/main_table_g2_reproduced.json")

    # ---- 与论文存档逐项核对 ----
    ref_path = PKG_ROOT / "data" / "paper_results" / "main_table_g2.json"
    if ref_path.exists():
        ref = json.load(open(ref_path, encoding="utf-8"))
        print("\n==== 锚点核对（复现值 vs 论文存档值）====")
        ok_all = True
        for ds in DATASETS:
            for tag in ("FTR", "FTR_G2"):
                for key in ("auroc", "acc_at_rho", "best_acc", "best_rho"):
                    a, b = out[ds][tag][key], ref[ds][tag][key]
                    match = abs(a - b) < 5e-4
                    ok_all &= match
                    flag = "OK " if match else "MISMATCH"
                    print(f"[{flag}] {ds}.{tag}.{key}: {a} vs {b}")
        m = out["mcnemar_source"]["g2_vs_always"]
        r = ref["mcnemar_source"]["g2_vs_always"]
        print(f"[{'OK ' if abs(m['delta_pp'] - r['delta_pp']) < 0.02 and abs(m['p'] - r['p']) < 0.01 else 'MISMATCH'}] "
              f"mcnemar g2_vs_always: {m} vs {r}")
        print("==== 全部一致 ====" if ok_all else "==== 存在不一致项，请检查 ====")


if __name__ == "__main__":
    main()
