# Recovered supplementary artifacts

Recovered on 2026-12-03 from the original local `SKR_local` experiment directory. The submitted manuscript is unchanged.

## TARG k=20 (Table S11)

- `scripts/reference/targ_k20.py`: original Qwen NF4 teacher-forcing collection script; retains local paths and requires original token/logit shards and CUDA.
- `data/current/supplementary/targ_{domain}.npz`: IDs, k=1 uncertainty `s1`, k<=20 mean uncertainty `sK`, direct-error labels and RAG correctness. Short continuations use their actual available token count, not padding to 20.
- `results/reference/targ_k20_results.json`: aggregate historical output and matched retrieval counts.
- `python src/replay_targ.py`: CPU reconstruction of the recorded aggregate AUROCs/accuracies. It does not rerun the generator.

The `agree` field is the fraction of items whose first-step gap differs by less than 0.01 (25.46--29.28% across domains). A cache-based audit on 2026-12-07 gives gap-level Pearson correlations of 0.99652--0.99782 and Spearman correlations of 0.99070--0.99424. The tolerance rate and the correlations measure absolute numerical closeness and association, respectively. See the [per-domain audit results](../results/reference/targ_fidelity_audit_20261207.json) and [audit script](../scripts/reference/audit_targ_fidelity.py). Run `python scripts/reference/audit_targ_fidelity.py` from the repository root to regenerate that report without a GPU.

This is a new audit of released caches, not a recovered historical calculation of the manuscript's exact value 0.993; the origin of that value was not located in the searched local sources. The original `agree` field and historical results remain unchanged.

The historical AUROC routine assigns ranks without averaging ties; the replay retains that behavior for exact compatibility.

## SKR

- `scripts/reference/skr_knn_repro.py`: SimCSE BERT-base pooler embeddings; labels represent retrieval better/worse; unchanged cases are removed from the bank; k=5..10. The domain-specific training prior replaces the original hard-coded Temporal prior, a declared adaptation.
- `scripts/reference/skr_targ_variant.py`: alternative self-knowledge-label rule shipped with TARG, k=5 and 10.
- `results/reference/skr_knn_results.json` and `skr_targ_variant_results.json`: aggregate outputs.
- `data/current/supplementary/skr_splits.json`: original split IDs (historical filename was certified_method_splits.json); these held-out experiments are not the primary five-fold OOF protocol.

No saved per-query SKR decisions, encoder embeddings, or neighbour lists were found. The original scripts only wrote aggregate JSON. These outputs can be inspected but cannot be independently recomputed from aggregate JSON alone. Full reruns require the encoder and adaptation of the original data paths; the release does not claim a cached CPU SKR replay.

Recorded results must be read literally: some RetrievalQA k settings gain 1/617 in accuracy and save a small nonzero fraction of calls; retrieval rates across all SKR k settings include values below 98%. The aggregate output is preserved without editing it to match rounded prose. No paper change or new generation was performed for this addendum.
