# FTR-RAG：基于首 token 内部状态的自适应检索路由 —— 论文复现包

## Reproducibility artifact (English summary)

This repository accompanies the FTR-RAG submission, *Confidence-Gated First-Token Probing for Efficient Adaptive Retrieval-Augmented Generation*. FTR uses the hidden state and output entropy at the first generated token to route each query either to direct answering or retrieval-augmented answering.

The repository is a **CPU-only reproducibility artifact**. It includes compact cached features, answer-correctness caches, baseline decision caches, result anchors, and scripts for reproducing the paper's routing analyses. It does not distribute language-model weights, retrieval indexes, raw full-layer activations, or external corpora. The package is approximately 102 MiB excluding local environments.

Quick start (Windows PowerShell):

```powershell
$env:PYTHONUTF8 = "1"
pip install -r requirements.txt
python src/run_twostage_table.py
```

The primary strict check is the deployed two-stage pipeline: it reproduces 41/41 source- and transfer-domain anchors. `VALIDATION.md` records the validation environment, version-sensitive checks, and the distinction between the complete CPU artifact and the minimal reviewer bundle.

For a compact, source-domain reviewer check, see the separately packaged `FTR-rag-review-lite` artifact. Its contents are intentionally not duplicated here.

> 对应论文：原始工程 `D:/py_project/GAG/RetrievalQA/paper/` 中维护的投稿主文与补充材料
> （论文文件不随本包分发）。本包只提供轻量特征缓存、CPU 复现代码和论文结果归档。
> 方法：FTR（First-Token Routing）——用生成首 token 的隐状态（tap65 层位）+ 标准化输出熵
> 训练轻量两级逻辑回归探针，预测"直接回答会不会错"，据此在 {直接回答, 检索后回答} 间路由。
> **本包为纯 CPU 复现包**：不依赖 GPU 与大模型推理，从特征缓存直接复现论文路由实验核心结果。

---

## 1. 目录结构

```
FTR-rag/
├── README.md                    # 本文件（实验指南）
├── experiment.md                # 实验介绍及结果（与论文、附录、补充材料逐表对应）
├── requirements.txt
├── src/                         # 代码
│   ├── export_features.py       # 从原始工程大体积特征缓存导出紧凑特征（数据准备）
│   ├── data_io.py               # 特征 / 答案 / 基线数据加载
│   ├── ftr_probe.py             # FTR 探针：两级 LR + G2 高斯门控（5 折 OOF）
│   ├── baselines.py             # 对比基线实现：TAARE / DRAGIN-RIND×3 / Adaptive-RAG×2 / Self-RAG†
│   ├── routing.py               # 路由评估：top-k 固定预算 / 自由阈值 / 精确 McNemar
│   ├── run_main_table.py        # 一键复现：表 3/3d/5/6 的 G2 OOF 口径核心数字 + 锚点核对
│   ├── run_twostage_table.py    # 一键复现：论文正文部署口径 表 2 FTR 行 / 表 3 / 表 4 + 锚点核对
│   ├── run_baselines.py         # 一键复现：论文表 2b / 2b†（全部对比方法）+ 锚点核对
│   └── ctrla_delong.py          # CtrlA-style 对照逐题分数复算 + 同折配对 DeLong（表 A1 支撑）
├── experiments_reference/       # GPU 依赖的原始实验脚本存档（决策重采 / bge 抽取 / Self-RAG 推理、
│                                #   路径指向原始工程，本包内不直接运行）：
│                                #   taare_eval / dragin_rind_eval / dragin_rind_full /
│                                #   adaptive_rag_lm_compare / selfrag_fix_rerun /
│                                #   selfrag_alloc_quality / cross_domain_6baseline /
│                                #   auroc_significance / fit_source_probe
├── data/                        # 论文直接使用的数据
│   ├── benchmark/
│   │   ├── retrievalqa.jsonl            # 主基准 n=2468（RetrievalQA, ACL Findings 2024）
│   │   └── data_statistics.jsonl        # 数据集统计（论文表 1）
│   ├── features/                        # 紧凑特征（由 export_features.py 生成，共 ~80 MB）
│   │   ├── retrievalqa_qwen7b.npz       # Qwen2.5-7B 首 token L18 隐状态 + 熵 + wrong 标签
│   │   ├── nq_qwen7b.npz                # BEIR-NQ（跨域）
│   │   ├── hotpot_qwen7b.npz            # HotpotQA（跨域多跳）
│   │   ├── squad_qwen7b.npz             # SQuAD v2（单跳验证，已切片 L18）
│   │   └── hotpot_llama8b.npz           # Llama-3.1-8B HotpotQA（跨模型，L20）
│   ├── answers/                         # 始终检索路径逐题正确性缓存（与特征按题序对齐）
│   ├── baselines/
│   │   ├── taare_qwen7b_decisions.jsonl # TAARE 基线路由决策（表 2 显著性配对用；GPU 决策缓存）
│   │   ├── selfrag_fixed_predictions.jsonl  # Self-RAG† 两路答案 + 标准答案（n=1271 原生子集）
│   │   ├── selfrag_first_token_probs.jsonl  # Self-RAG† 判据概率 score_norm（按 question_id 对齐）
│   │   └── error_cases.jsonl            # 152 个误路由案例（补充材料表 S5 可追溯来源）
│   ├── features/                        # + qwen7b_noidk_rind_full.npz（DRAGIN 完整三信号序列）
│   │                                    #   + qwen7b_noidk_bge_emb.npz（Adaptive-RAG LM 版 embedding 缓存）
│   └── paper_results/                   # 论文全部表格数字的最终存档 JSON（25 个文件）
└── results/
    └── main_table_g2_reproduced.json    # 本包 CPU 复现输出
```

## 2. 环境

Python ≥ 3.10，仅三个依赖：

```bash
pip install -r requirements.txt    # numpy / scikit-learn / scipy
```

参考归档环境：Python 3.13.15、scikit-learn 1.9.1、numpy 2.5.4、scipy 1.18.1（Windows，纯 CPU）。
建议在 Windows 控制台先启用 UTF-8 输出：`$env:PYTHONUTF8 = "1"`。完整的提交前验证记录、
版本敏感项和提交清单见 [VALIDATION.md](VALIDATION.md)。

## 3. 快速验证（纯 CPU）

```bash
cd FTR-rag
$env:PYTHONUTF8 = "1"           # Windows PowerShell；避免非 ASCII 日志编码问题
python src/run_twostage_table.py # 约 4 分钟：正文部署口径 表 2 FTR 行 / 表 3 / 表 4
python src/run_main_table.py    # 约 3 分钟：G2 OOF 口径核心数字（main_table_g2 存档）
python src/run_baselines.py     # 约 3 分钟：表 2b / 2b†（全部对比方法）
python src/ctrla_delong.py      # 约 2 分钟：CtrlA-style 探针 0.885 / DeLong p=0.82 逐位复现
```

> **两套评估口径**：论文正文表 2（FTR 行）/ 表 3 / 表 4 / 表 6 使用**部署两级管线口径**
> （`run_twostage_table.py` 复现，对应 `tables_twostage_update.json` 等存档，源域 AUROC 0.896）；
> 表 5 零样本列与跨模型部分使用 **G2 单级 OOF 口径**（`run_main_table.py`，对应
> `main_table_g2.json`，源域 AUROC 0.8837~0.8914）。两套口径的对应关系见
> `experiment.md` 第 5 节与附录 A 表 A1 注。

`run_main_table.py`：加载紧凑特征 → 5 折 OOF 训练 base LR 与 G2 门控 → ρ* 预算与自由阈值
两种口径路由评估 → 源域表 2 显著性（G2 vs 始终检索 / TAARE / DRAGIN-RIND，精确 McNemar）
→ 跨模型熵零样本迁移（Qwen7B → Llama8B）。`data/paper_results/main_table_g2.json`
是论文归档锚点；不同 scikit-learn 小版本的 LR 优化与并列分数排序可能使少数固定预算细项略有变化，
不应将其与部署两级管线的严格逐项验证混为一谈。

`run_baselines.py`：FTR 两级管线（折种子 20240613）+ DRAGIN-RIND 三口径（首 token 熵 /
全生成 max 熵 / 完整三信号）+ Adaptive-RAG 两版（TF-IDF / bge embedding 缓存）+ TAARE
（决策缓存评估）+ Self-RAG†（n=1271 分配质量）。`unified_baseline_compare.json` 与
`selfrag_alloc_quality.json` 为论文归档锚点；TF-IDF 在固定预算边界存在并列分数时，分配结构统计
会随排序实现变化，验证时应以 AUROC、固定预算准确率和自由检索率最优准确率为主。

关键锚点（复现值 = 论文存档值）：

| 锚点 | 值 |
|---|---|
| 源域 FTR / FTR-G2 OOF AUROC（G2 管线） | 0.8914 / 0.8837 |
| FTR 两级管线 AUROC（表 2b 口径） | 0.9050 |
| G2 自由阈值 vs 始终检索 | +0.41pp，精确 McNemar p=0.041 |
| FTR 自由 ρ 最优（表 2b） | 0.6264 @ ρ=0.760（+0.49pp vs 始终检索） |
| DRAGIN-RIND：首 token 熵 / 完整三信号 AUROC | 0.8125 / 0.5935 |
| Adaptive-RAG：TF-IDF / LM(bge) AUROC | 0.8234 / 0.8393 |
| TAARE acc / 触发率 | 0.5648 / 0.405 |
| Self-RAG† AUROC；sanity τ=0.1 | 0.7296；29.4% @ 91.4% ✓ |
| 四数据集 acc@ρ*、best_acc、best_rho | 逐项一致（见运行输出） |
| Llama8B 熵零样本 AUROC（HotpotQA） | 0.749 ≈ 域内 0.749（论文 0.748 ≈ 0.747） |

## 4. 数据说明

### 4.1 紧凑特征（data/features）

原始工程的特征缓存为全层隐状态（单个 npz 0.9~2.2 GB）；论文路由实验只用三类信号，
`src/export_features.py` 已将其切片导出为紧凑格式（每个数据集 10~20 MB）：

| 键 | 含义 |
|---|---|
| `H` (n, d) float16 | 生成首 token 第 65% 深度层隐状态（tap65 规则：Qwen 29 层取 L18，Llama 33 层取 L20） |
| `entropy` (n,) | prefill 末位标准化输出熵 |
| `wrong` (n,) | 直接回答（不检索）正确性标签，1=错；判定口径：`--no-idk` 强制回答 + 归一化子串匹配 |

如需从原始工程重新导出：

```bash
python src/export_features.py --repo D:/py_project/GAG/RetrievalQA
```

### 4.2 数据口径要点（写作/复现易错点）

1. 主基准为 RetrievalQA n=2468（其中 1271 题需外部检索）；NQ / HotpotQA / SQuAD 为跨域验证臂。
2. 特征与答案缓存**按题序对齐**，不可重排其一。
3. 折种子约定：主表/消融 `SEED=20260101`；G2 门控带宽 τ=0.7（源域选定，跨模型平台）。
4. 对比基线的**分析与评估**已全部收进本包（`src/baselines.py`，纯 CPU）：DRAGIN-RIND
   三口径、Adaptive-RAG 两版、Self-RAG† 分配质量可从缓存完整复现；仅 TAARE 与 Self-RAG
   的**决策/推理侧**依赖 GPU（TAARE few-shot 决策、Self-RAG nf4 推理），本包携带其
   决策/答案缓存，重采脚本存档于 `experiments_reference/`。
5. 表 2b† Self-RAG 分配质量基于 1271 题原生子集，与主表（2468 题）绝对数值不可比。

## 5. 结果存档索引（data/paper_results/ ↔ 论文表格）

| 论文位置 | 存档文件 |
|---|---|
| 表 2 / 3 / 3d（六条件、ρ* 成本-精度、门控消融） | `main_table_g2.json`（本包可复现） |
| 表 2b（baseline 正式复现 + Self-RAG†） | `unified_baseline_compare.json`、`selfrag_alloc_quality.json` |
| 表 2c（与联合微调范式对比） | `selfrag_fixed_rerun.json` |
| 表 2d（AUROC 显著性，DeLong + bootstrap） | `auroc_significance.json`（+ `_scores.npz` 逐题分数）；部署两级口径 `auroc_significance_twostage.json`；表 A1 CtrlA-style 行复算脚本 `src/ctrla_delong.py` |
| 层位 / 门宽选择存档（防泄漏协议佐证） | `layer_scan.json`（逐层扫描，源域全量 OOF 选定 L18）、`band_gate_design.json`（τ 网格选定 0.7） |
| 表 3b / 3c / 4（分配质量、自由检索率、触发结构） | `perfect_rho_method_comparison.json`、`perfect_rho_analysis.json`、`perfect_rho_trigger_structure.json` |
| 表 5 / 5b（跨域零样本迁移与门控融合） | `transfer_g2.json` |
| 表 6 / 6c（跨模型迁移） | `band_gate_cross_model.json` |
| 表 6b（特征与融合方式消融） | `feature_gate_ablation_g2.json`、`entropy_unique_contribution.json` |
| 表 3e（延迟） | `latency_analysis.json`、`latency_qwen7b.json` |
| 表 6d（规模泛化 1.5B/4B/7B） | `scale_generalization_g2.json` |
| 5.5 节（检索后门控不可行、设计变体验证） | `ctx_usability.json`、`band_gate_design.json` |
| 补充材料表 S1–S7 | 对应关系见 `experiment.md` 第 9 节（附录 A 表 A1–A4 与补充材料表 S1–S7 分列） |

## 6. GPU 侧完整流程（本包之外）

特征与答案缓存的生成（一次性）依赖大模型推理，在原始工程
`D:/py_project/GAG/RetrievalQA` 中完成（环境：`miniconda3/envs/power_of_noise`）：

```bash
# 1) 检索索引 + 三策略推理（不检索/总是检索/自适应）→ always_ret_*.jsonl
python -m src.cli retrieve && python -m src.cli run
# 2) 首 token 隐状态 + 熵 logit 缓存（各模型/数据集）
python -m src.gen_positions_chunked
# 3) 之后进入本包 CPU 流程：python src/export_features.py --repo <工程根>
```

其余 GPU 依赖实验（TAARE/DRAGIN 决策重采、Self-RAG nf4 推理、bge embedding 抽取、
延迟微基准）的原始脚本存档于 `experiments_reference/`（脚本内路径指向原始工程，
在原工程环境中运行）；完整命令见原始工程 `paper/论文数据与复现指南.md`
第 4 节（Stage C / Stage D / Stage F）。

## 7. 引用

- 基准数据集：RetrievalQA（Zhang et al., Findings of ACL 2024）
- 生成器：Qwen2.5-7B-Instruct（nf4）、Llama-3.1-8B-Instruct（nf4）
- 基线：TAARE、DRAGIN-RIND（ACL 2024）、Adaptive-RAG（NAACL 2024）、Self-RAG（ICLR 2024）
