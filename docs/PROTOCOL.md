# Current experiment protocol

## Signals and splits

Seed: 20260101; five stratified outer folds. For standard OOF scores, fit on all outer training samples (80%) and score 20%. For frozen decisions, split the outer training samples into fit/validation = 75/25 (60/20/20 of all samples); select the threshold on validation and apply unchanged to outer test samples. Standard OOF and nested frozen predictions are distinct arrays. The `matched_*` arrays preserve the 60%-fit OOF comparisons.

Qwen hidden state: first generated token fed back, input to zero-based block 18 (`hidden_states[18]`); dimension 3584. Llama: block 20; dimension 4096. Entropy is from the prefill next-token distribution. The decision is after first-token feedback, before completion of a direct answer.

Stage 1: training-only StandardScaler and balanced LogisticRegression(C=0.03, solver=liblinear, max_iter=2000). Stage 2: training-only scaler and balanced LR(C=1.0) on [logit(p1), entropy]. Gate width 0.7; mean/std calculated on fitting data. See `src/ftr_core.py` for the exact implementation.

## Metrics

Exact budget K = sum(direct_wrong), chosen using evaluation labels. Higher score means retrieve. This is an analysis diagnostic, not a deployable selection of K. Retrospective saving scans sorted OOF scores using evaluation direct/RAG correctness and reports the maximum saving at loss <=1 percentage point relative to always retrieve. It is neither a held-out guarantee nor a certification. Frozen-mask results are computed separately from validation-selected thresholds.

The original `alloc`/`max_skip_at_pp` routines retain their NumPy sort behavior for numeric compatibility. Later audit scripts may explicitly use stable sorting; avoid silently changing tie handling. `reproduce_current.py` preserves reference metric behavior.

## Comparator fidelity

`first_token_entropy`: output entropy proxy; does not reproduce DRAGIN attention weighting or generation-time retrieval. `tfidf_question_proxy`: fold-trained TF-IDF/LR binary proxy, not Adaptive-RAG's T5 three-route classifier. `first_token_margin`: the historical Fig.2/Table-IV margin cache is negative top-1/top-2 **logit** gap from stored float16 logits, not an independently trained TARG implementation. Mean/max entropy requires a completed direct generation and has different decision cost. The single-layer hidden probe is an internal ablation, not a full CtrlA reproduction.

TA-ARE variants preserve sampled generator decisions; they can be audited by ID. The CPU replay entry point does not regenerate these decisions. Multi-token TARG scripts, per-question scores and aggregate results are now included, together with SKR scripts, split IDs and aggregate outputs. Only TARG has an additional CPU score-replay entry point; SKR has no saved per-question decision/embedding cache. See `docs/SUPPLEMENTARY.md`. The archived source scripts retain their original model/data paths and are not portable GPU/encoder reruns. The legacy archive is a separate historical artifact, not evidence that current missing scripts or caches are released.

## Coverage and limits

Replay verifies current primary Qwen metrics (Tables I-IV, frozen S1/S2 point results and corresponding figures). Transfer verifies source-to-target Qwen AUROCs and Llama/hidden ablations (Tables V-VIII and S6). `results/reference/g2_revision_validation.json` preserves paired significance/control results; CPU entry points do not recalculate every supplementary CI/p-value. Timing reports are hardware-specific, five warm questions/domain; they are not an integrated online speedup measurement. RetrievalQA uses provided contexts and has no measured local retrieval timings.

Normalized alias substring matching can credit long answers containing a reference alias. RAG contexts can repair or harm an answer; ranking direct-answer errors is not identical to ranking retrieval benefit. Optional G2 improves some ranking metrics but need not improve deployed accuracy. These limitations are part of the released results.
