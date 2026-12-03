"""Measure warm query encoding, top-100 search and top-five reranking separately."""
from contextlib import ExitStack
import sys
from time import perf_counter

import numpy as np

from collect_qwen_aligned import OUT, ROOT, rows, save

sys.path.insert(0, str(ROOT.parent / "src"))
from run_paper_qwen import service
from vailna_rag.store import Store


def timed(function, *args):
    start = perf_counter()
    result = function(*args)
    return result, (perf_counter() - start) * 1000


def main():
    rng = np.random.default_rng(20260101)
    domains = ("nq", "squad", "hotpot", "triviaqa")
    inputs = {}
    report = dict(samples_per_domain=5, retrievalqa="Uses published contexts", domains={})
    with service("embedding", 18781) as encoder:
        for domain in domains:
            with ExitStack() as stack:
                store = Store(ROOT / f"{domain}-p95")
                stack.callback(store.close)
                assert encoder.identity() == store.manifest["embedding_model"]
                questions = rows(OUT / f"{domain}_contexts.jsonl")
                indices = rng.choice(len(questions), size=6, replace=False)
                inputs[domain] = []
                for index in indices:
                    row = questions[index]
                    vector, embed = timed(encoder.embed, [row["question"]])
                    candidates, search = timed(store.search, vector[0], 100)
                    inputs[domain].append((row, candidates, embed, search))
    with service("reranking", 18782) as reranker:
        for domain, inputs_for_domain in inputs.items():
            records = []
            for row, candidates, embed, search in inputs_for_domain:
                texts = [doc["title"] + "\n" + doc["text"] for doc in candidates]
                ranking, rerank = timed(reranker.rerank, row["question"], texts)
                assert len(candidates) == 100 and len(ranking) == 5
                records.append(dict(question_id=row["question_id"], embedding_ms=embed, search_ms=search,
                                    reranking_ms=rerank, total_ms=embed + search + rerank))
            samples = records[1:]
            report["domains"][domain] = dict(rows=samples, median_ms={
                key: float(np.median([row[key] for row in samples]))
                for key in ("embedding_ms", "search_ms", "reranking_ms", "total_ms")})
            save(OUT / "new_retrieval_latency.json", report)
            print(domain, report["domains"][domain]["median_ms"], flush=True)


if __name__ == "__main__":
    main()
