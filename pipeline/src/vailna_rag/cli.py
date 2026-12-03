"""Build encoded artifacts, retrieve candidates, rerank and answer."""
import argparse
import json

from .client import LlamaClient
from .store import Store, build


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build_parser = sub.add_parser("build")
    build_parser.add_argument("--input", required=True, help="JSONL (_id/id, title, text), or UTF-8 .txt")
    build_parser.add_argument("--output", required=True)
    build_parser.add_argument("--method", choices=("fixed", "recursive", "semantic"), default="fixed")
    build_parser.add_argument("--size", type=int, default=512)
    build_parser.add_argument("--overlap", type=int, default=64)
    build_parser.add_argument("--p95", action="store_true", help="Set size from original-document P95 and overlap to size//8")
    build_parser.add_argument("--semantic-threshold", type=float, default=0.65)
    build_parser.add_argument("--backend", choices=("flat", "hnsw", "numpy"), default="flat")
    build_parser.add_argument("--batch-size", type=int, default=8)
    build_parser.add_argument("--limit", type=int)
    build_parser.add_argument("--embedding-url", default="http://127.0.0.1:8081")
    for command in ("search", "ask"):
        query = sub.add_parser(command)
        query.add_argument("--artifact", required=True)
        query.add_argument("--query", required=True)
        query.add_argument("--embedding-url", default="http://127.0.0.1:8081")
        query.add_argument("--rerank-url", default="http://127.0.0.1:8082")
        query.add_argument("--generation-url", default="http://127.0.0.1:8080")
        query.add_argument("--generator", choices=("llama-cpp", "nf4"), default="llama-cpp")
        query.add_argument("--model", default=r"D:\python_project\modules\models\generation\transformers\Qwen2.5-7B-Instruct")
        query.add_argument("--top-k", type=int, default=100)
        query.add_argument("--top-n", type=int, default=5)
        query.add_argument("--skip-rerank", action="store_true")
        query.add_argument("--search-backend", choices=("numpy", "flat", "hnsw"))
        query.add_argument("--ef-search", type=int, default=128)
        query.add_argument("--max-tokens", type=int, default=128)
        query.add_argument("--context-chars", type=int, default=12000)
        query.add_argument("--p95-context", action="store_true", help="Truncate each selected block at stored original-document P95")
    args = parser.parse_args()
    client = LlamaClient(args.embedding_url)
    if args.command == "build":
        result = build(args.input, args.output, client, args.method, args.size, args.overlap,
                       args.backend, args.batch_size, args.limit, args.semantic_threshold, args.p95)
    else:
        if args.top_n < 1 or args.top_n > args.top_k or args.context_chars < 1:
            parser.error("Require 1 <= top-n <= top-k and context-chars > 0")
        store = Store(args.artifact)
        try:
            if client.identity() != store.manifest["embedding_model"]:
                raise ValueError("Embedding model identity differs from the artifact")
            candidates = store.search(client.embed([args.query])[0], args.top_k,
                                      args.search_backend, args.ef_search)
            if args.skip_rerank:
                selected = candidates[:args.top_n]
            else:
                ranking = LlamaClient(args.rerank_url).rerank(
                    args.query, [row["title"] + "\n" + row["text"] for row in candidates], args.top_n
                )
                selected = [dict(candidates[i], rerank_score=score) for i, score in ranking]
            result = {"query": args.query, "candidate_count": len(candidates), "results": selected}
            if args.command == "ask":
                contexts = []
                remaining = args.context_chars
                per_context = args.context_chars
                if args.p95_context:
                    profile = store.manifest.get("original_document_length_profile")
                    if not profile:
                        raise ValueError("--p95-context requires an artifact built with --p95")
                    per_context = profile["p95"]
                for row in selected:
                    if remaining <= 0:
                        break
                    text = row["text"][:min(remaining, per_context)]
                    contexts.append(dict(row, text=text))
                    remaining -= len(text)
                result["contexts_used"] = contexts
                if args.generator == "nf4":
                    from .generation import NF4Generator
                    generator = NF4Generator(args.model)
                else:
                    generator = LlamaClient(args.generation_url)
                result["answer"] = generator.answer(args.query, contexts, args.max_tokens)
                result["generation_backend"] = args.generator
        finally:
            store.close()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
