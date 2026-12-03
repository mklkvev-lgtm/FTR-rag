# FTR-RAG — current IAENG manuscript artifact

**Submitted version: IJCS_261203MjT (IAENG IJCS, 2026-12-03).**

*Knowledge-Need-Aware RAG via First-Token Probing with an Optional Gaussian Gate.*

FTR estimates direct-answer error risk using a first-generated-token hidden state and prefill output entropy. FTR-U is the ungated two-stage logistic probe; FTR-G2 adds a Gaussian gate with fixed width 0.7. Generation uses Qwen2.5-7B-Instruct in NF4; Llama-3.1-8B-Instruct is used for cross-model analysis.

> 此版本以新版本地生成结果为准。旧版 AUROC 0.896、44.2% 节省等结果和代码已整体移到 `legacy/`，不再是默认复现入口。新版 RetrievalQA AUROC 为 **0.8848**、1-pp 回溯节省为 **45.06%**。

## Quick start: CPU reproduction

Python 3.10+; no GPU, model download or external API is required for the analysis below.

```bash
python -m pip install -r requirements.txt
python src/reproduce_current.py
python src/reproduce_current.py --refit
python src/reproduce_transfer.py
python src/refit_text_baseline.py
python src/replay_targ.py
```

- **Replay** verifies SHA-256 checksums and recomputes AUROC, fixed-budget accuracy, retrospective savings and frozen-mask metrics from per-question scores.
- **Refit** rebuilds both FTR probes from compact same-generation features, including the nested validation threshold for fixed G2. It compares predictions against the released caches. `--domain retrievalqa` limits the replay/refit run.
- **Transfer** refits Qwen hidden-only ablations, Qwen source-domain transfer and all five Llama domain probes; verifies cached reference AUROCs.
- Cached baseline scores can be replayed; this does **not** reimplement the full published DRAGIN, Adaptive-RAG or CtrlA systems.

**Release scope:** this is feature-level CPU reproduction, not a one-command end-to-end generation rerun. Multi-token TARG (Table S11) scripts, per-question score caches and aggregate results are included; SKR-kNN scripts, split IDs and aggregate results are also included. SKR per-question decisions and encoded neighbour-bank features were not saved by the original scripts. See [supplementary artifact details](docs/SUPPLEMENTARY.md). TA-ARE decision caches are included for audit; a dedicated portable Table S10 replay is not supplied. Some supplementary statistics are preserved as reference reports rather than fully rerun by the CPU commands. See [coverage](docs/PROTOCOL.md#coverage-and-limits).

Output is written to `results/current_*.json`. Original reference outputs are under `results/reference/`. Refit runtime depends on CPU/BLAS; small floating-point differences may occur with different numerical libraries.

## Current results

| Domain | Questions | Direct accuracy | Always retrieve | FTR-G2 AUROC | Exact-budget accuracy | Retrospective saving at <=1 pp loss |
|---|---:|---:|---:|---:|---:|---:|
| RetrievalQA | 2468 | 48.70% | 64.71% | 0.8848 | 63.37% | 45.06% |
| NQ | 2255 | 28.47% | 68.51% | 0.6871 | 61.24% | 6.96% |
| SQuAD v2 | 1292 | 20.28% | 81.27% | 0.6911 | 71.75% | 3.02% |
| HotpotQA | 1300 | 28.00% | 61.00% | 0.8323 | 58.08% | 19.85% |
| TriviaQA Clean | 1144 | 62.06% | 89.77% | 0.8303 | 83.57% | 34.09% |

These are **different operating points**. RetrievalQA exact-budget saving is 48.70% with a 1.34-pp loss; 45.06% is the retrospective <=1-pp operating point. Neither is a certified guarantee. Frozen validation thresholds satisfy the 1-pp constraint on RetrievalQA and SQuAD v2 only. See [protocol and limitations](docs/PROTOCOL.md).

## Layout

- `src/`: portable current CPU replay/refit/transfer code.
- `data/current/features/`: compact Qwen L18 / Llama L20 features, IDs, entropy and labels.
- `data/current/scores/`: OOF scores and frozen decisions, plus cached uncertainty/text baselines.
- `data/current/questions/`: minimal ID/question rows used for text routing.
- `data/current/decisions/`: five TA-ARE prompt-variant decision caches per domain (filenames retain collection names).
- `data/current/manifest.json`: SHA-256 and size inventory.
- `results/reference/`: current frozen reports, gate significance, control and timing reports.
- `figures/`: current PNG and vector PDF figures.
- `scripts/redraw_figures.py`: reproduce Figs. 2 and 3 from saved fold results.
- `pipeline/`: chunking, indexing, retrieval/reranking and generation implementation, including llama.cpp HTTP and Transformers NF4 generation.
- `scripts/reference/`: original local GPU collection/evaluation scripts; **archival source with workstation paths**, not portable one-command reproduction.
- `legacy/`: intact initial repository artifact and its historical anchors. Its claims refer to the old result set only.

## Pipeline and GPU regeneration

Detailed Chinese workflow documentation: [RAG pipeline README](pipeline/README.md) (models, P95 chunking, FAISS, reranking, exact generation prompts, checkpoints and evaluation boundaries).

```bash
python -m pip install -e pipeline
python -m vailna_rag --help
python -m vailna_rag.generation --help
```

Retrieval additionally needs embedding/reranking services and dataset/index preparation; NF4 needs a CUDA-compatible PyTorch, Transformers, Accelerate and bitsandbytes installation. We do not pin a universal CUDA wheel. Models, raw corpora, indexes and full-vocabulary logits are not distributed. The CPU release reproduces routing analyses from captured features, **not** a fresh end-to-end generation run. Original collection scripts are included for methodology inspection and adaptation.

For figures: `pip install matplotlib` then `python scripts/redraw_figures.py`.

## Data provenance

The scored set has 8,459 questions. The local benchmark's RetrievalQA portion uses 2,468 PopQA/TriviaQA questions from the archived 2,785-question mixed release, excluding its time-sensitive/tool-use portions; it is not the original 1,271-question RetrievalQA evaluation set. Eight SQuAD associations are excluded. HotpotQA uses the 61.00% always-retrieve top-5 context-only prompt version, not the later knowledge-supplement experiment. See [provenance](docs/DATA.md) and [validation](VALIDATION.md).

External dataset/model rights remain with their original owners. Questions are supplied as evaluation identifiers/text, not as a new licensed corpus; consult upstream licenses before reuse. No new license is asserted for third-party material.
