"""HTTP interfaces for llama-server embedding, reranking and generation."""
import time

import numpy as np
import requests


def normalize(vectors):
    values = np.asarray(vectors, dtype=np.float32)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Embeddings must be a finite two-dimensional array")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms <= 0):
        raise ValueError("Embedding contains a zero vector")
    return np.ascontiguousarray(values / norms)


class LlamaClient:
    def __init__(self, base_url, timeout=180):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()

    def request(self, method, path, payload=None):
        for attempt in range(3):
            try:
                response = self.session.request(
                    method, self.base_url + path, json=payload, timeout=self.timeout
                )
                if response.status_code in (429, 502, 503, 504) and attempt < 2:
                    time.sleep(attempt + 1)
                    continue
                response.raise_for_status()
                return response.json()
            except (requests.ConnectionError, requests.Timeout):
                if attempt == 2:
                    raise
                time.sleep(attempt + 1)
        raise RuntimeError("Request retries exhausted")

    def identity(self):
        models = self.request("GET", "/v1/models")["data"]
        if len(models) != 1:
            raise ValueError("Use a server serving exactly one embedding model")
        return models[0]["id"]

    def embed(self, texts, batch_size=8):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        batches = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            data = self.request("POST", "/v1/embeddings", {"input": batch})["data"]
            data = sorted(data, key=lambda row: row["index"])
            if [row["index"] for row in data] != list(range(len(batch))):
                raise ValueError("Embedding response indices do not match input")
            batches.append(normalize([row["embedding"] for row in data]))
        if not batches:
            raise ValueError("Cannot embed an empty list")
        return np.concatenate(batches)

    def rerank(self, query, documents, top_n=5, batch_size=16):
        scores = []
        for start in range(0, len(documents), batch_size):
            batch = documents[start:start + batch_size]
            response = self.request("POST", "/reranking", {
                "query": query, "documents": batch, "top_n": len(batch)
            })
            rows = response.get("results", response.get("data"))
            if rows is None or sorted(row["index"] for row in rows) != list(range(len(batch))):
                raise ValueError("Reranker must return one score per document")
            for row in rows:
                score = float(row["relevance_score"])
                if not np.isfinite(score):
                    raise ValueError("Non-finite reranking score")
                scores.append((start + row["index"], score))
        return sorted(scores, key=lambda pair: (-pair[1], pair[0]))[:top_n]

    def answer(self, question, contexts, max_tokens=128):
        evidence = "\n\n".join(
            f"[{i}] {row.get('title', '')}\n{row['text']}"
            for i, row in enumerate(contexts, 1)
        )
        instruction = "Answer concisely using the supplied evidence. Cite evidence numbers."
        user_prompt = f"Evidence:\n{evidence}\n\nQuestion: {question}"
        if not contexts:
            instruction = "Use your own knowledge to answer concisely. Only include the answer."
            user_prompt = question
        response = self.request("POST", "/v1/chat/completions", {
            "messages": [
                {"role": "system", "content": instruction},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0,
            "max_tokens": max_tokens,
        })
        return response["choices"][0]["message"]["content"]
