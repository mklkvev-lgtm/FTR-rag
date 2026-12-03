# Current release validation — 2026-12-03

Environment: Windows, Python 3.13 virtual environment; NumPy 2.5.5, scikit-learn 1.9.1, SciPy 1.18.1.

- `python src/reproduce_current.py`: PASS, 105 numeric anchors, all five Qwen domains, SHA-256 checks for 51 current data files.
- `python src/reproduce_current.py --refit`: PASS, 115 anchors, FTR-U/G2 OOF scores and nested frozen G2 masks rebuilt from released features.
- `python src/reproduce_transfer.py`: PASS, 38 checks across five domains, Qwen hidden ablation, Qwen cross-domain and Llama/entropy transfer.

These validations use **current** outcomes and features. `legacy/VALIDATION.md` describes a different, historical cache set. Supplemental significance and GPU-generated decision reports are preserved as references; this validation does not claim every supplementary statistic or a fresh GPU generation has been rerun.
`python src/refit_text_baseline.py`: PASS, five domain TF-IDF/LR predictions match the released baseline scores. Python compilation and current figure regeneration also passed.

Supplementary recovery: `python src/replay_targ.py`: PASS, 20 numeric checks across five domains, plus question-ID and correctness-label alignment. SKR aggregate reports are archived; no per-query SKR replay is claimed.
