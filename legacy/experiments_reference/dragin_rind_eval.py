"""DRAGIN-RIND 核心机制复现：基于 token 不确定性的动态检索触发。

DRAGIN (Su et al., ACL 2024) 的 RIND (Real-time Information Needs Detection) 组件
通过评估 LLM 生成过程中的 token 不确定性（注意力熵 + token 重要性 + 语义重要性）
来决定何时触发检索。官方仓库 github.com/oneal2000/DRAGIN。

本复现在我们的 Qwen-7B + bge 检索管线上实现 RIND 的核心决策机制：
- 不确定性信号：首 token 输出分布的熵（已有 logit_feats npz）
- 决策规则：熵 > 阈值 τ → 触发检索（用 always_ret 答案）；否则用 draft（no-ret 答案）
- 阈值扫描：τ ∈ [0.05, 5.0]，找最优 e2e acc

与 FTR 探针的区别：
- FTR: LR(tap65 隐状态 + 熵) → 学习到的决策边界
- DRAGIN-RIND: 原始熵阈值 → 无学习，直接阈值
- 这是 DRAGIN 论文的核心主张：无需训练，即插即用

用法：
    python experiments/nq_transfer/dragin_rind_eval.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    # 加载首 token 熵（logit_feats 产物）
    logits = np.load(ROOT / "results/gen_positions/qwen7b_noidk_logits.npz", allow_pickle=True)
    entropy = logits["entropy"].astype(float)  # (2468,)
    p1 = logits["p1"].astype(float)
    margin = logits["margin"].astype(float)

    # 加载两臂答案
    noret = [json.loads(l) for l in (ROOT / "results/model_target/qwen7b_noidk.jsonl").open(encoding="utf-8")]
    always = [json.loads(l) for l in (ROOT / "results/deploy/always_ret_qwen7b_noidk.jsonl").open(encoding="utf-8")]
    n = len(noret)
    assert len(always) == n

    # 对齐校验
    ids_noret = [r["question_id"] for r in noret]
    ids_always = [r["question_id"] for r in always]
    assert ids_noret == ids_always, "两臂 question_id 不对齐"

    # correct 数组
    corr_noret = np.array([1 - r["wrong"] for r in noret], dtype=int)  # wrong=1 → correct=0
    corr_always = np.array([r["correct"] for r in always], dtype=int)

    # needs_retrieval 标签（数据集金标）
    needs_ret = np.array([r["needs_retrieval"] for r in noret], dtype=int)

    print(f"n={n}, noret acc={corr_noret.mean():.4f}, always acc={corr_always.mean():.4f}")
    print(f"entropy: mean={entropy.mean():.3f} median={np.median(entropy):.3f} min={entropy.min():.3f} max={entropy.max():.3f}")
    print(f"needs_retrieval rate: {needs_ret.mean():.4f}")

    # ---- DRAGIN-RIND: 熵阈值扫描 ----
    # 熵 > τ → 触发检索（用 always 答案）；熵 ≤ τ → 用 draft（no-ret 答案）
    thresholds = np.concatenate([
        np.arange(0.05, 1.0, 0.05),
        np.arange(1.0, 3.0, 0.1),
        np.arange(3.0, 5.5, 0.25),
    ])

    results = []
    for tau in thresholds:
        retrieve = (entropy > tau).astype(int)
        rho = retrieve.mean()
        # e2e: 检索的题用 always 答案，不检索的用 noret 答案
        corr = np.where(retrieve == 1, corr_always, corr_noret)
        acc = corr.mean()
        # 救回/拖累
        rescued = int(((retrieve == 1) & (corr_always == 1) & (corr_noret == 0)).sum())
        hurt = int(((retrieve == 1) & (corr_always == 0) & (corr_noret == 1)).sum())
        # 触发于答对题/答错题
        trig_on_correct = int(((retrieve == 1) & (corr_noret == 1)).sum())
        trig_on_wrong = int(((retrieve == 1) & (corr_noret == 0)).sum())
        results.append({
            "tau": float(tau),
            "rho": float(rho),
            "acc": float(acc),
            "rescued": rescued,
            "hurt": hurt,
            "trig_on_correct": trig_on_correct,
            "trig_on_wrong": trig_on_wrong,
        })

    # 找最优
    best = max(results, key=lambda r: r["acc"])
    best_matched = min(results, key=lambda r: abs(r["rho"] - 0.4186))  # 与 FTR 同检索率

    print(f"\n=== DRAGIN-RIND 熵阈值扫描 ===")
    print(f"{'τ':>6} {'ρ':>6} {'acc':>7} {'rescued':>8} {'hurt':>6} {'Δalways':>9}")
    print("-" * 50)
    for r in results[::4]:  # 每 4 个打印一个
        delta = r["acc"] - corr_always.mean()
        print(f"{r['tau']:>6.2f} {r['rho']:>6.3f} {r['acc']:>7.4f} {r['rescued']:>8} {r['hurt']:>6} {delta:>+9.4f}")
    print(f"...")

    print(f"\n=== 最优 ===")
    print(f"  τ*={best['tau']:.3f}  ρ={best['rho']:.3f}  acc={best['acc']:.4f}  Δalways={best['acc']-corr_always.mean():+.4f}")
    print(f"  rescued={best['rescued']}  hurt={best['hurt']}")

    print(f"\n=== 同检索率（ρ≈0.4186，与 FTR 对齐）===")
    print(f"  τ={best_matched['tau']:.3f}  ρ={best_matched['rho']:.3f}  acc={best_matched['acc']:.4f}  Δalways={best_matched['acc']-corr_always.mean():+.4f}")

    # ---- 对照基线 ----
    print(f"\n=== 全量对照 ===")
    print(f"{'方法':<25} {'acc':>7} {'ρ':>6} {'Δalways':>9}")
    print("-" * 52)
    print(f"{'不检索':<25} {corr_noret.mean():>7.4f} {0.0:>6.3f} {corr_noret.mean()-corr_always.mean():>+9.4f}")
    print(f"{'始终检索':<25} {corr_always.mean():>7.4f} {1.0:>6.3f} {0.0:>+9.4f}")
    print(f"{'DRAGIN-RIND (最优τ)':<25} {best['acc']:>7.4f} {best['rho']:>6.3f} {best['acc']-corr_always.mean():>+9.4f}")
    print(f"{'DRAGIN-RIND (ρ≈FTR)':<25} {best_matched['acc']:>7.4f} {best_matched['rho']:>6.3f} {best_matched['acc']-corr_always.mean():>+9.4f}")
    print(f"{'FTR (tap65+ent LR)':<25} {0.4510:>7.4f} {0.4186:>6.3f} {0.4510-corr_always.mean():>+9.4f}")
    print(f"{'Draft-BERT':<25} {0.4514:>7.4f} {0.4186:>6.3f} {0.4514-corr_always.mean():>+9.4f}")
    print(f"{'Q-BERT':<25} {0.4230:>7.4f} {0.4186:>6.3f} {0.4230-corr_always.mean():>+9.4f}")
    print(f"{'Oracle':<25} {(np.maximum(corr_noret, corr_always)).mean():>7.4f} {'var':>6}")

    # McNemar: DRAGIN 最优 vs always
    corr_dragin = np.where(entropy > best["tau"], corr_always, corr_noret)
    ab = int(((corr_dragin == 1) & (corr_always == 0)).sum())
    ba = int(((corr_dragin == 0) & (corr_always == 1)).sum())
    p = min(binomtest(min(ab, ba), ab + ba, 0.5).pvalue * 2, 1.0) if ab + ba > 0 else 1.0
    print(f"\nMcNemar DRAGIN(最优) vs always: ab={ab} ba={ba} Δ={(ab-ba)/n*100:+.1f}pp p={p:.4f}")

    # 保存
    out = {
        "method": "DRAGIN-RIND (entropy threshold)",
        "source": "Su et al., ACL 2024, github.com/oneal2000/DRAGIN",
        "n": n,
        "noret_acc": float(corr_noret.mean()),
        "always_acc": float(corr_always.mean()),
        "oracle_acc": float(np.maximum(corr_noret, corr_always).mean()),
        "best": best,
        "matched_rho_ftr": best_matched,
        "curve": results,
        "note": "RIND核心：token不确定性（首token熵）>阈值→触发检索。无训练，即插即用。",
    }
    out_path = ROOT / "results/deploy/dragin_rind.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nsaved -> {out_path}")


if __name__ == "__main__":
    main()
