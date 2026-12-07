# Data and generation provenance

Current feature exports come from `paper-qwen/aligned-qwen` collected in the local reproduction workspace. Per-file hashes are recorded in `data/current/manifest.json`; original configuration and alignment audits are in `results/reference/`.

Qwen: Qwen2.5-7B-Instruct, NF4 with double quantization and bf16 compute; greedy, input <=4096 tokens (left truncated), <=64 new tokens, plain-text prompt (chat template disabled in the recorded run). Direct prompt: `Please use your own knowledge to answer the questions. Only include the answer in your response and try to be concise.` RAG prompt: `Please use the provided context to answer the question. Only include the answer in your response and try to be concise.` Contexts are numbered and followed by question and `Answer:`. See `pipeline/src/vailna_rag/generation.py` and original collection scripts for exact newlines, stopping and feedback extraction.

RetrievalQA: archived mixed benchmark subset, 2468 PopQA/TriviaQA questions, original top-5 released contexts in original order. Upstream RetrievalQA: https://github.com/hyintell/RetrievalQA . The local subset must not be described as the original 1271-item RetrievalQA set. Raw benchmark records are not included in this release; the aligned question text, features and scores are provided under `data/current/`.

NQ (2255), SQuAD v2 (1292 scored; 8 excluded), HotpotQA (1300), TriviaQA Clean (1144): the paper-aligned subsets, not the full public datasets. BGE-M3 embeddings retrieve top100, FP16 BGE reranker selects top5. P95 chunk caps and partial overlap are corpus-specific; TriviaQA evidence units are natural paragraphs. Retrieval contexts and generated outputs are retained locally, not included in this compact release. The separate full HotpotQA 7405-query experiment is not the current paper subset.

All question IDs in each score cache must match its feature file exactly. `wrong` is direct-answer incorrectness; `rag` is retrieved-answer correctness. Llama exports include validity flags and unscored labels; filter `correct>=0` and `valid` before alignment, as done by `reproduce_transfer.py`.

No raw corpora, model weights, full logits or private credentials are uploaded. Original upstream data licenses continue to apply. Export provenance records the experiment source and hashes; reference scripts may contain local Windows paths as historical execution configuration.
