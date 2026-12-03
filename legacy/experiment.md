# FTR-RAG 实验介绍及结果

> 本文：**FTR（First-Token Routing）——基于首 token 内部状态的自适应检索路由**
> 对应文档：论文正文与附录 A 明细见原始工程 `D:/py_project/GAG/RetrievalQA/paper/`
> （`论文中间稿撰写_v2.12.docx`；`补充材料_Supplementary_Material_v2.docx`，表 S1–S7）
> 本文档逐节给出每个实验的**介绍 → 数据来源 → 结果**，全部数字可在 `data/paper_results/` 与 `results/main_table_g2_reproduced.json` 中追溯。标注 ★ 的部分已在本包内用纯 CPU 管线完整复现（33 项锚点逐项一致）。

---

## 1. 研究问题与方法概述

RAG 系统中"要不要为当前问题检索"是成本与精度的核心权衡。已有自适应检索方法三类缺陷：

| 类别 | 代表 | 缺陷 |
|---|---|---|
| LLM 自判 | TAARE | LLM 无法可靠自评（源域 −5.67pp，p<0.0001） |
| 免训练不确定性信号 | DRAGIN-RIND | 首 token 熵是隐状态在词表分布上的标量投影，混合偶然/认知不确定性 |
| 问题文本分类器 | Adaptive-RAG | 丢弃模型内部状态 |

**FTR**：读取生成首 token 时刻的隐状态（tap65 层位规则：65% 深度，Qwen2.5-7B 取 L18）+ prefill 末位标准化输出熵，训练两级逻辑回归探针（stage-1 LR on 隐状态 → stage-2 LR on [logit 分数; 熵]），并引入 **G2 高斯门控融合**：s = (1−w)·z_base + w·z_ent，w = exp(−0.5·(z_base/τ)²)，τ=0.7。按风险分数在 {直接回答, 检索后回答} 间路由。

四个核心主张：① 参数知识边界在首 token 隐状态中可探测；② 探针的**规则**（层位+管线+重训流程）可跨域复用，权重零样本迁移有限；③ 熵是唯一可跨模型零样本迁移的信号；④ 路由价值存在数据域边界（参数可答率 >50% 正向，<30% 打平）。

## 2. 实验设置

- **数据集**（4+1 个）：RetrievalQA 源域 n=2468（数据见 `data/benchmark/retrievalqa.jsonl`）；跨域 BEIR-NQ n=2255、HotpotQA n=1300、SQuAD v2 n=1300；TriviaQA 验证域（补充材料表 S6）。
- **生成器**：Qwen2.5-7B-Instruct（nf4，主）、Llama-3.1-8B-Instruct（nf4，跨模型对照）。
- **统一口径**：`--no-idk` 强制回答、greedy 解码、归一化子串匹配判定；5 折 OOF（折种子 20260101）；显著性用配对精确 McNemar（精度）与 DeLong + bootstrap（AUROC）。
- **对比条件**：不检索 / 始终检索 / TAARE / DRAGIN-RIND / Adaptive-RAG / **FTR / FTR-G2** / Oracle。

## 3. 主实验：源域成本-精度路由（论文表 2 / 3 / 3d）★

> **口径说明**：论文正文表 2（FTR 行）/ 表 3 / 表 4 / 表 6 的最终数字采用**部署两级管线口径**
> （Stage-1 LR(C=0.03) → Stage-2 LR(C=1.0) → G2 门控 τ=0.7，5 折 OOF，seed 20260101），
> 由 `python src/run_twostage_table.py` 复现（41 项锚点逐位一致，见第 10 节）；
> 下表与表 3d 的 base/G2 分解为 **G2 单级 OOF 口径**（`run_main_table.py`，
> `main_table_g2.json`），两者关系见附录 A 表 A1 注的口径一/口径二界定。

**介绍**：在同一 5 折划分下比较各方法的风险分辨力（AUROC）与路由收益（ρ* 预算 = 直接答错率 54.3% 的 top-k 固定预算；自由最优阈值给出上限参照）。
**数据**：`results/twostage_tables_reproduced.json`（部署口径复现）↔ `data/paper_results/tables_twostage_update.json`；`results/main_table_g2_reproduced.json`（G2 OOF 口径）↔ `data/paper_results/main_table_g2.json`。

**论文正文部署口径数字**（`run_twostage_table.py` 逐位复现）：

| 表 | 内容 | 论文值 |
|---|---|---|
| 表 2 FTR 行 | 自由工作点 acc 0.627 @ 检索率 78.5%，+0.53pp，AUROC **0.896** | ✓ |
| 表 3 五域 FTR@ρ* | 60.94%/1.22pp/82.1%/92·57（源域）等全部 30 项 | ✓ |
| 表 4 FTR 列（≤1pp 最大省检索率） | 44.2% / 7.6% / 3.7% / 19.5% / 36.1% | ✓ |

**G2 单级 OOF 口径**（方法内分解对照，`main_table_g2.json`）：

| 方法 | AUROC | acc@ρ* | 自由最优 (acc, ρ) | Δ vs 始终检索 |
|---|---|---|---|---|
| 始终检索 | — | 0.6216 | — | — |
| TAARE（触发率 0.405） | — | — | — | 负增益*** |
| DRAGIN-RIND（熵阈值 0.05，触发率 0.851） | 0.813 | — | — | −0.36pp ns |
| **FTR（base）** | **0.891** | 0.6114 | (0.626, 0.780) | **+0.45pp** |
| **FTR-G2** | 0.884 | 0.6082 | **(0.6256, 0.870)** | **+0.41pp，p=0.041** |

- 表 2 配对显著性（精确 McNemar，源域）：G2 vs 始终检索 **+0.41pp（p=0.041）**；vs TAARE +6.08pp（p<10⁻⁶）；vs DRAGIN-RIND +0.77pp（p=0.018）。
- 表 3：四数据集 ρ* 成本-精度（复现值与存档逐项一致，NQ best +0.18~0.27pp、HotpotQA +0.31~0.38pp、SQuAD −0.31pp 打平）。
- 表 3d 门控消融：FTR（线性）vs FTR-G2 同折对比，即上表两行。

**AUROC 显著性（表 2d，`auroc_significance.json`）**：FTR-G2 0.8837 vs Adaptive-RAG-LM 0.8393（Δ+0.044，DeLong Holm p=5.1×10⁻⁸）、vs Adaptive-RAG-TFIDF 0.8234（p=1.0×10⁻¹¹）、vs DRAGIN 首 token 熵 0.8125（p=4.0×10⁻³³）、vs DRAGIN 完整三信号 0.5935（p=8.5×10⁻¹²⁴）、vs MeanEnt 0.6968 / MaxEnt 0.6567——全部 Holm 校正后 p<10⁻⁷。FTR-G2 vs FTR-linear ΔAUROC p=0.135（不显著，两种门控定位为精度-鲁棒性权衡）。

**Baseline 正式复现（表 2b，`unified_baseline_compare.json`）★本包 CPU 可复现**（`python src/run_baselines.py`，38 项锚点逐项一致）。固定 ρ=0.543 口径下：

| 方法 | AUROC | 固定ρ acc | 分配准确率 | 不能答触发 | 漏救回/误拖累 | 自由ρ最优 acc（Δ） |
|---|---|---|---|---|---|---|
| **FTR 两级管线（本文）** | **0.905** | **0.614** | **0.826** | **0.840** | **91/46** | **0.6264（+0.49pp）** |
| DRAGIN-RIND 完整三信号 | 0.594 | 0.555 | 0.553 | 0.589 | 228/55 | 0.6212（−0.04pp） |
| DRAGIN-RIND 仅熵（max 生成） | 0.657 | 0.562 | 0.586 | 0.619 | 212/55 | 0.6220（+0.04pp） |
| DRAGIN-RIND 仅熵（首 token） | 0.813 | 0.599 | 0.750 | 0.769 | 118/58 | 0.6203（−0.12pp） |
| Adaptive-RAG（TF-IDF） | 0.823 | 0.588 | 0.740 | 0.760 | — | 0.6216（+0.00pp） |
| Adaptive-RAG（LM/bge） | 0.839 | 0.590 | 0.756 | 0.775 | — | 0.6216（+0.00pp） |
| TAARE（决策缓存评估） | — | 0.565 | — | — | — | — |

Self-RAG† 行（`selfrag_alloc_quality.json`★可复现，sanity τ=0.1 复现 29.4% @ 91.4%）：AUROC 0.730，漏救回 142/341。基线代码见 `src/baselines.py`；TAARE/Self-RAG 的 GPU 推理侧重采脚本存档于 `experiments_reference/`。

## 4. 与联合微调范式对比（表 2c，`selfrag_fixed_rerun.json`）

Self-RAG 修复后 τ=0.1 达 29.4% @ 91.4% 检索率；始终检索上界 31.2%；同底座 vanilla 26.1% @ 80.3%（与原文完全一致）。FTR 以免训练探针在 2468 题主基准上达到 62.6%，分配质量 AUROC 0.884 > Self-RAG 的 0.730。

## 5. 跨域迁移与少样本重训（表 5 / 5b，`transfer_g2.json`）

**介绍**：源域探针权重零样本迁移到目标域 vs 域内 5 折重训 vs 少样本（k=400）重训。
**结果（NQ，G2 AUROC）**：零样本 0.679 → 域内重训 0.704（bootstrap 增益显著，P(Δ≤0)=0.006 系）；HotpotQA 重训后 0.826（多跳需目标域数据）；SQuAD 零样本 0.621 → 重训 0.651。**单跳 > 多跳零样本迁移**为系统性规律；少样本 k=400 即接近全量重训收益（~+3pp），成本远低于 Adaptive-RAG 的全量 silver labels。

## 6. 跨模型泛化（表 6 / 6c，`band_gate_cross_model.json`）★部分

**介绍**：Qwen2.5-7B → Llama-3.1-8B（HotpotQA）。熵是标量信号（维度无关）可零样本迁移；隐状态权重因表示空间不对齐（3584 维 vs 4096 维）不可直接迁移，需层位规则迁移（L18→L20）+ 目标域重训。
**本包复现**（`results/main_table_g2_reproduced.json` → `cross_model_hotpot`）：

| 口径 | AUROC |
|---|---|
| 熵零样本迁移（Qwen 1 维 LR → Llama 熵） | **0.749** |
| Llama 熵域内 | 0.749 |
| Llama 隐状态+熵域内重训（5 折 OOF，L20） | 0.790 |

熵零样本迁移几乎无损（0.749 ≈ 0.749），与论文存档（0.748 ≈ 0.747，差 0.001 来自一维 LR 标准化细节）一致，直接支撑论文"跨模型用熵先行、可行时再重训隐状态分支"的部署建议。

## 7. 消融与失败分析（表 6b 及 5.5 节）

- **特征与融合消融**（`feature_gate_ablation_g2.json` + `entropy_unique_contribution.json`）：隐状态贡献主导，熵提供跨域/跨模型互补；带内三分解见存档。
- **检索后门控不可行**（`ctx_usability.json`）：检索臂探针 AUROC 仅 0.584 ≈ 随机（不检索臂 0.826）——检索后的错误来源（召回上限、截断、抽取失败）是**外生的**，不体现在生成器内部状态。最终系统形态锁定为 **FTR 前置路由 + 无门控**。
- **门控设计变体验证**（`band_gate_design.json`）：5 变体中高斯门控最优，带内交互失败模式（0.905→0.884）佐证 G2 设计。
- **误路由案例**（`data/baselines/error_cases.jsonl`）：152 例（96 漏救回 + 56 误拖累），含 question_id、两路答案、路由分数、错误类型，5 例标记 `in_table_6e=true`，可逐条追溯。

## 8. 延迟与规模泛化（表 3e / 6d）

- **延迟**（`latency_analysis.json` + `latency_qwen7b.json`，Qwen2.5-7B nf4，批 1）：探针+门控开销 **0.053 ms**（占直接回答路径 0.005%）；直接回答期望延迟 1118.5 ms vs 始终检索 1803.9 ms；ρ=0.5 时端到端节省约 20%+（`savings_by_rho`）。
- **规模泛化**（`scale_generalization_g2.json`，1.5B/4B/7B，同折同口径）：FTR 线性 AUROC 随规模单调 0.816 → 0.852 → 0.891；首 token 隐状态信号强度随模型能力增长。

## 9. 附录 A 与补充材料数据对应

**附录 A（论文正文随附，表 A1–表 A4）**：

| 附录表 | 内容 | 数据来源（data/paper_results/ 或 data/） |
|---|---|---|
| 表 A1 | Baseline 复现对比（含 CtrlA-style 行） | `unified_baseline_compare.json`、`targ_margin_baseline.json`；CtrlA-style 行见下 |
| 表 A1 CtrlA-style 行 | 受控复现 CtrlA 探针：AUROC 0.885。**两套口径分别配对，不可交叉**——口径一「主表 OOF 系」FTR_G2 0.884，同折 DeLong p=0.817；口径二「部署两级工作点系」FTR_G2 0.896（表 A1 FTR 行数值），p=0.051 边缘显著。**非官方实现，仅作探针信号级对照，不列入正文主对比、不计入"显著优于基线"范围** | 口径一：`auroc_significance_scores.npz`（逐题分数）+ `src/ctrla_delong.py` ★；口径二：`auroc_significance_twostage.json` + `experiments_reference/auroc_significance_twostage.py` |
| 表 A2 | 固定预算设定下三方法分配质量对比 | `unified_baseline_compare.json` + `perfect_rho_method_comparison.json` |
| 表 A3 | 零样本迁移下的门控融合 | `transfer_g2.json` |
| 表 A4 | 门控消融明细 | `main_table_g2.json` + `feature_gate_ablation_g2.json` |
| 附录 A 防泄漏协议 | 层位/带宽为源域级超参数的选定存档 | `layer_scan.json`（逐层扫描）、`band_gate_design.json`（τ 网格） |

**补充材料（独立文档 `补充材料_Supplementary_Material_v2.docx`，表 S1–S7）**：

| 补充材料表 | 内容 | 数据来源（data/paper_results/ 或 data/） |
|---|---|---|
| 表 S1 | 自由检索率下最优路由增益（上限参照，含 TriviaQA 验证域） | `perfect_rho_analysis.json` + `taare_qwen7b*.json` ×4 + `dragin_rind.json` |
| 表 S2 | ρ* 预算下触发结构对比（不能答触发率/能答触发率/漏救回） | `perfect_rho_trigger_structure.json`（结构）+ `main_table_g2.json`（精度代价）★ |
| 表 S3 | 单查询延迟分解（Qwen2.5-7B，批 1，挂钟中位数） | `latency_analysis.json`（components_ms） |
| 表 S4 | 不同检索率下期望延迟与端到端节省 | `latency_analysis.json`（savings_by_rho） |
| 表 S5 | 代表性误路由案例（漏救回 / 误拖累各例） | `data/baselines/error_cases.jsonl`（`in_table_6e=true` 的 5 例） |
| 表 S6 | 跨模型高斯门控增益（各模型域内 5 折 OOF AUROC） | `band_gate_cross_model.json` + `scale_generalization_g2.json`；本包复现见第 6 节 ★ |
| 表 S7 | 检索臂对照实验：检索后门控可行性检验（检索臂 0.584 / 不检索臂 0.827 / 最优回退 −1.7pp） | `ctx_usability.json` + `collect_ret_probe` 产物（原始工程） |

## 10. 复现验证记录

四个一键脚本（纯 CPU），**锚点全部一致**：

- `python src/run_twostage_table.py`（约 4 分钟）：**论文正文部署口径** 41 项锚点——
  表 2 FTR 自由工作点（0.6268 @ 78.5%，+0.53pp，AUROC 0.8959）、表 3 五域 FTR@ρ*
  （acc/cost/alloc/missed/hurt/auroc 全部逐位相等）、表 4 五域 ≤1pp 最大省检索率
  （0.4417/0.0758/0.0369/0.1954/0.3610）、表 2 DRAGIN 行存档锚点（触发率 0.8509、
  acc 0.6179）。对应存档：`tables_twostage_update.json`、`deployable_skip_twostage.json`。
- `python src/run_main_table.py`：33 项锚点——四数据集 × {FTR, FTR-G2} × {auroc, acc_at_rho,
  best_acc, best_rho} 逐值相等；McNemar +0.41pp / p=0.041 一致；DRAGIN 触发率 0.8509、
  TAARE 触发率 0.405 校验通过；跨模型熵零样本 0.749 ≈ 论文 0.748（0.001 差来自一维 LR
  标准化细节，方向与结论不变）。
- `python src/run_baselines.py`：38 项锚点——表 2b 六方法 × {固定ρ acc, 分配准确率,
  不能答/能答触发率, AUROC} + 自由ρ最优 acc 逐值相等；Self-RAG† AUROC 0.7296 一致且
  sanity τ=0.1 复现 29.4% @ 91.4%。
- `python src/ctrla_delong.py`：表 A1 CtrlA-style 行的逐题分数复算（约 2 分钟）——
  从包内特征重算 CtrlA_probe（仅隐状态 LR，5 折 OOF，折种子 20260101，与 FTR 同折）、
  FTR_linear/FTR_G2 与 AdaptiveRAG_LM，四列分数与存档 `auroc_significance_scores.npz`
  相关=1.000000、AUROC 四位小数全等；三组 DeLong 检验 z/p 逐位一致：
  FTR_G2 vs CtrlA_probe Δ=−0.0013 / p=0.8172（不显著，论文 p=0.82）、
  FTR_linear vs CtrlA_probe +0.0065 / p=0.0090、
  FTR_linear vs AdaptiveRAG_LM +0.0521 / p=7.6e-11。
  双口径披露：部署两级工作点口径（`auroc_significance_twostage.json`）下
  FTR_G2 0.896 对 CtrlA 0.885，Δ=+0.011，p=0.051 边缘显著。

输出文件：`results/twostage_tables_reproduced.json`、`results/main_table_g2_reproduced.json`、`results/baseline_compare_reproduced.json`。
