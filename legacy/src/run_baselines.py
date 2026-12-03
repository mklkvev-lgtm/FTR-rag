# -*- coding: utf-8 -*-
"""CPU 一键复现：论文表 2b（统一口径 baseline 对比）与表 2b†（Self-RAG 分配质量）。

流程（全部 CPU，约 2~4 分钟）：
  1. FTR 两级管线 5 折 OOF（折种子 20240613，与 fit_source_probe 一致）；
  2. DRAGIN-RIND 三种口径（首 token 熵 / 全生成 max 熵 / 完整三信号）；
  3. Adaptive-RAG 两版（TF-IDF / bge embedding 缓存）；
  4. 固定 ρ=54.3% 分配质量 + 自由 ρ 最优 acc 两套指标；
  5. Self-RAG†（n=1271 原生子集）：sanity τ=0.1 应复现 91.4%/29.4%；
  6. 与 data/paper_results/unified_baseline_compare.json、selfrag_alloc_quality.json
     逐项核对锚点。

用法（在 FTR-rag 目录下）：
  python src/run_baselines.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_io import PKG_ROOT, load_features, load_always_correct, load_taare_mask
from routing import outcome_mask, mcnemar_p
import baselines as bl


def main():
    # ---- 加载（源域 RetrievalQA，n=2468）----
    H, ent, wrong = load_features("retrievalqa_qwen7b.npz")
    corr_always = load_always_correct("retrievalqa")
    corr_noret = 1 - wrong
    n = len(wrong)
    questions = [json.loads(l)["question"] for l in
                 open(PKG_ROOT / "data" / "answers" / "always_ret_retrievalqa.jsonl", encoding="utf-8")]

    # ---- 各方法分数 ----
    print("计算 FTR 两级管线 OOF ...")
    scores = {"FTR(两级管线)": bl.ftr_two_stage_oof(H, ent, wrong)}

    zr = np.load(PKG_ROOT / "data" / "features" / "qwen7b_noidk_rind_full.npz", allow_pickle=True)
    scores["DRAGIN-RIND完整(H·amax·s)"] = bl.dragin_rind_full(zr["ent"], zr["amax"], zr["s"], zr["n_gen"])
    scores["DRAGIN-RIND仅熵(max生成)"] = bl.dragin_ent_max(zr["ent"], zr["n_gen"])
    scores["DRAGIN-RIND仅熵(首tok)"] = bl.dragin_ent_firsttok(ent)

    print("计算 Adaptive-RAG TF-IDF / LM ...")
    scores["Adaptive-RAG(TF-IDF)"] = bl.adaptive_rag_tfidf(questions, wrong)
    ze = np.load(PKG_ROOT / "data" / "features" / "qwen7b_noidk_bge_emb.npz", allow_pickle=True)
    scores["Adaptive-RAG(LM/bge)"] = bl.adaptive_rag_lm(ze["bge_emb"], wrong)

    # ---- 评估：固定 ρ 分配质量 + 自由 ρ 最优 ----
    rho_star = wrong.mean()
    k = int(n * rho_star)
    always_acc = corr_always.mean()
    fixed, free = {}, {}
    for name, sc in scores.items():
        fixed[name] = bl.eval_fixed_rho(sc, k, wrong, corr_noret, corr_always)
        a, r = bl.best_acc_free(sc, corr_noret, corr_always)
        free[name] = {"acc": round(float(a), 4), "rho": round(float(r), 4),
                      "delta_pp": round(float((a - always_acc) * 100), 2)}
        print(f"{name:<28} AUROC={fixed[name]['auroc']:.4f}  固定ρ acc={fixed[name]['acc']:.4f}  "
              f"自由ρ最优 {free[name]['acc']:.4f}@{free[name]['rho']:.3f} ({free[name]['delta_pp']:+.2f}pp)")

    # ---- TAARE（缓存决策 → 评估）----
    taare_mask = load_taare_mask("retrievalqa")
    taare_acc = np.where(taare_mask, corr_always, corr_noret).mean()
    fixed["TAARE(决策缓存)"] = {"acc": round(float(taare_acc), 4), "auroc": None,
                                "note": "决策由 GPU few-shot 推理产出，重采见 experiments_reference/taare_eval.py"}
    print(f"TAARE acc={taare_acc:.4f}  rho={taare_mask.mean():.4f}")

    # ---- Self-RAG†（n=1271，独立口径）----
    sr = bl.selfrag_alloc_quality(PKG_ROOT / "data" / "baselines" / "selfrag_fixed_predictions.jsonl",
                                  PKG_ROOT / "data" / "baselines" / "selfrag_first_token_probs.jsonl")
    print(f"Self-RAG† AUROC={sr['auroc']}  sanity τ=0.1: {sr['sanity_tau_0.1']} (expect 0.914/0.294)")

    out = {"n": n, "rho_star": round(float(rho_star), 4), "always_acc": round(float(always_acc), 4),
           "fixed_rho": fixed, "free_rho": free, "selfrag_dagger": sr}
    out_dir = PKG_ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    json.dump(out, open(out_dir / "baseline_compare_reproduced.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("saved -> results/baseline_compare_reproduced.json")

    # ---- 锚点核对 ----
    ref = json.load(open(PKG_ROOT / "data" / "paper_results" / "unified_baseline_compare.json", encoding="utf-8"))
    print("\n==== 锚点核对：表 2b（复现值 vs 论文存档值）====")
    ok_all = True
    key_map = {
        "FTR(两级管线)": "FTR(本文)",
        "DRAGIN-RIND完整(H·amax·s)": "DRAGIN-RIND完整(ℋ·amax·s)",
        "DRAGIN-RIND仅熵(max生成)": "DRAGIN-RIND仅熵(max生成)",
        "DRAGIN-RIND仅熵(首tok)": "DRAGIN-RIND仅熵(首tok)",
        "Adaptive-RAG(TF-IDF)": "Adaptive-RAG(TF-IDF)",
        "Adaptive-RAG(LM/bge)": "Adaptive-RAG(LM/bge)",
    }
    for mine, refk in key_map.items():
        for metric in ("acc", "alloc_acc", "cannot_trig", "can_trig", "auroc"):
            a, b = fixed[mine][metric], ref["fixed_rho"][refk][metric if metric != "auroc" else "auc"]
            match = abs(a - b) < 5e-4
            ok_all &= match
            print(f"[{'OK ' if match else 'MISMATCH'}] {refk}.{metric}: {a} vs {b}")
    for mine in key_map:
        a, b = free[mine]["acc"], ref["free_rho"][key_map[mine]]["acc"]
        match = abs(a - b) < 5e-4
        ok_all &= match
        print(f"[{'OK ' if match else 'MISMATCH'}] free_rho.{key_map[mine]}.acc: {a} vs {b}")

    sr_ref = json.load(open(PKG_ROOT / "data" / "paper_results" / "selfrag_alloc_quality.json", encoding="utf-8"))
    s_ok = (abs(sr["auroc"] - sr_ref["at_rho_0.543"]["auroc"]) < 5e-4
            and abs(sr["sanity_tau_0.1"]["tau_0.1_acc"] - 0.294) < 5e-4)
    ok_all &= s_ok
    print(f"[{'OK ' if s_ok else 'MISMATCH'}] Self-RAG† auroc={sr['auroc']} vs "
          f"{sr_ref['at_rho_0.543']['auroc']}；sanity τ=0.1 → 29.4%")

    print("==== 全部一致 ====" if ok_all else "==== 存在不一致项，请检查 ====")


if __name__ == "__main__":
    main()
