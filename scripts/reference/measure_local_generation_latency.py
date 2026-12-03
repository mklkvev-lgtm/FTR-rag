"""Measure warm batch-one Qwen generation with cached top-five contexts."""
import json
from time import perf_counter

import numpy as np

from collect_qwen_aligned import NF4Generator, OUT, rows, save


def main():
    config = json.loads((OUT / "configuration.json").read_bytes())
    model = NF4Generator(config["model"], max_input_tokens=config["max_input"])
    rng = np.random.default_rng(20260101)
    domains = ("retrievalqa", "nq", "squad", "hotpot", "triviaqa")
    warmup = rows(OUT / "retrievalqa_contexts.jsonl")[0]
    for contexts in ([], warmup["contexts"]):
        model.answer(warmup["question"], contexts, config["max_new"])
    report = dict(samples_per_domain=5, batch_size=1, gpu=model.torch.cuda.get_device_name(),
                  scope="Warm prompt construction, tokenization, generation and detokenization with cached evidence",
                  domains={})
    for domain in domains:
        questions = rows(OUT / f"{domain}_contexts.jsonl")
        timings = []
        for index in rng.choice(len(questions), size=5, replace=False):
            row = questions[index]
            for mode in rng.permutation(["direct", "cached_top5"]):
                contexts = row["contexts"] if mode == "cached_top5" else []
                model.torch.cuda.synchronize()
                start = perf_counter()
                model.answer(row["question"], contexts, config["max_new"])
                model.torch.cuda.synchronize()
                timings.append(dict(question_id=row["question_id"], mode=str(mode),
                                    elapsed_ms=(perf_counter() - start) * 1000, **model.last_metadata))
        report["domains"][domain] = dict(rows=timings, median_ms={
            mode: float(np.median([row["elapsed_ms"] for row in timings if row["mode"] == mode]))
            for mode in ("direct", "cached_top5")})
        save(OUT / "new_generation_latency.json", report)
        print(domain, report["domains"][domain]["median_ms"], flush=True)


if __name__ == "__main__":
    main()
