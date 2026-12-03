"""Immutable builds with SQLite chunk metadata and memory-mapped vectors."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile

import numpy as np

from .chunking import split, validate
from .client import normalize


def documents(path, limit=None):
    path = Path(path)
    if path.suffix.lower() == ".txt":
        yield {"id": path.name, "text": path.read_text(encoding="utf-8"), "title": path.stem}
        return
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if limit is not None and number > limit:
                break
            row = json.loads(line)
            if not isinstance(row.get("text"), str):
                raise ValueError(f"Line {number} requires a string text field")
            yield {"id": str(row.get("_id", row.get("id", number))),
                   "text": row["text"], "title": str(row.get("title", ""))}


def new_index(backend, dimension):
    if backend == "numpy":
        return None
    import faiss
    if backend == "flat":
        return faiss.IndexFlatIP(dimension)
    index = faiss.IndexHNSWFlat(dimension, 32, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = 200
    return index


def build(source, output, client, method="fixed", size=512, overlap=64,
          backend="flat", batch_size=8, limit=None, semantic_threshold=0.65, p95=False):
    length_profile = None
    if p95:
        lengths = np.array([len(doc["text"]) for doc in documents(source, limit) if doc["text"].strip()], dtype=np.int64)
        if not len(lengths):
            raise ValueError("No non-empty documents for P95")
        size = int(np.quantile(lengths, 0.95, method="higher"))
        overlap = size // 8
        length_profile = {"quantile": 0.95, "method": "higher", "unit": "unicode_characters",
                          "documents": len(lengths), "p95": size,
                          "coverage": float(np.mean(lengths <= size)), "maximum": int(lengths.max())}
    validate(size, overlap)
    if backend not in ("numpy", "flat", "hnsw"):
        raise ValueError("Unknown index backend")
    if batch_size < 1 or (limit is not None and limit < 1):
        raise ValueError("Batch size and document limit must be positive")
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Artifact already exists: {output}. Choose a new output directory.")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".building-", dir=output.parent))
    db = sqlite3.connect(staging / "chunks.sqlite")
    matrix = None
    try:
        db.execute("CREATE TABLE chunks (vector_id INTEGER PRIMARY KEY, chunk_id TEXT UNIQUE, "
                   "doc_id TEXT, title TEXT, start_char INTEGER, end_char INTEGER, text TEXT)")
        db.execute("CREATE TABLE documents (doc_id TEXT PRIMARY KEY)")
        identity = client.identity()
        count = 0
        document_count = 0
        dimension = None
        index = None
        pending = []
        source_hash = hashlib.sha256()

        def flush(raw):
            nonlocal count, dimension, index
            if not pending:
                return
            vectors = client.embed([row[3] + "\n" + row[6] for row in pending], batch_size)
            if dimension is None:
                dimension = vectors.shape[1]
                index = new_index(backend, dimension)
            if vectors.shape[1] != dimension:
                raise ValueError("Embedding dimension changed during build")
            raw.write(vectors.tobytes())
            if index is not None:
                index.add(vectors)
            db.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?)", pending)
            count += len(pending)
            pending.clear()
            db.commit()

        with (staging / "vectors.raw").open("wb") as raw:
            for doc in documents(source, limit):
                db.execute("INSERT INTO documents VALUES (?)", (doc["id"],))
                document_count += 1
                source_hash.update(json.dumps(doc, sort_keys=True, ensure_ascii=False).encode("utf-8"))
                for chunk in split(doc["text"], method, size, overlap, client, semantic_threshold):
                    if not chunk.text.strip():
                        continue
                    vector_id = count + len(pending)
                    chunk_id = hashlib.sha256(
                        f"{doc['id']}:{chunk.start}:{chunk.end}:{chunk.text}".encode("utf-8")
                    ).hexdigest()
                    pending.append((vector_id, chunk_id, doc["id"], doc["title"], chunk.start, chunk.end, chunk.text))
                    if len(pending) == batch_size:
                        flush(raw)
                if document_count % 100 == 0:
                    print(f"documents={document_count} chunks={count}", flush=True)
            flush(raw)
        if count == 0:
            raise ValueError("No non-empty chunks found")
        matrix = np.lib.format.open_memmap(staging / "vectors.npy", mode="w+", dtype="float32", shape=(count, dimension))
        with (staging / "vectors.raw").open("rb") as raw:
            for start in range(0, count, 4096):
                rows = min(4096, count - start)
                matrix[start:start + rows] = np.fromfile(raw, dtype=np.float32, count=rows * dimension).reshape(rows, dimension)
        matrix.flush()
        del matrix
        matrix = None
        (staging / "vectors.raw").unlink()
        if index is not None:
            import faiss
            faiss.write_index(index, str(staging / "index.faiss"))
        manifest = {
            "format_version": 1, "documents": document_count, "chunks": count,
            "dimension": dimension, "dtype": "float32", "metric": "cosine",
            "normalized": True, "backend": backend, "embedding_model": identity,
            "embedding_url": client.base_url, "source": str(Path(source).resolve()),
            "source_records_sha256": source_hash.hexdigest(),
            "chunking": {"method": method, "unit": "unicode_characters", "size": size,
                         "overlap": overlap, "semantic_threshold": semantic_threshold},
            "encoding": "title + newline + chunk_text",
            "hnsw": {"M": 32, "efConstruction": 200} if backend == "hnsw" else None,
            "original_document_length_profile": length_profile,
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        db.close()
        os.rename(staging, output)
        return manifest
    except BaseException:
        if matrix is not None:
            del matrix
        db.close()
        shutil.rmtree(staging)
        raise


class Store:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest["format_version"] != 1:
            raise ValueError("Unsupported artifact format")
        self.vectors = np.load(self.directory / "vectors.npy", mmap_mode="r", allow_pickle=False)
        if self.vectors.shape != (self.manifest["chunks"], self.manifest["dimension"]):
            raise ValueError("Artifact vector shape does not match manifest")
        self.db = sqlite3.connect((self.directory / "chunks.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
        self.db.row_factory = sqlite3.Row
        self.index = None

    def close(self):
        self.db.close()
        del self.vectors
        self.index = None

    def search(self, vector, top_k=100, backend=None, ef_search=128):
        if top_k < 1 or ef_search < 1:
            raise ValueError("top_k and ef_search must be positive")
        query = normalize(np.asarray(vector, dtype=np.float32).reshape(1, -1))
        if query.shape[1] != self.manifest["dimension"]:
            raise ValueError("Query dimension does not match stored embeddings")
        backend = backend or self.manifest["backend"]
        k = min(top_k, len(self.vectors))
        if backend == "numpy":
            best_ids = np.empty(0, dtype=np.int64)
            best_scores = np.empty(0, dtype=np.float32)
            for start in range(0, len(self.vectors), 16384):
                scores = self.vectors[start:start + 16384] @ query[0]
                ids = np.concatenate((best_ids, np.arange(start, start + len(scores))))
                scores = np.concatenate((best_scores, scores))
                order = np.lexsort((ids, -scores))[:k]
                best_ids, best_scores = ids[order], scores[order]
        else:
            if backend != self.manifest["backend"]:
                raise ValueError("Build a matching FAISS index or use --search-backend numpy")
            import faiss
            if self.index is None:
                self.index = faiss.read_index(str(self.directory / "index.faiss"))
                if self.index.ntotal != len(self.vectors):
                    raise ValueError("FAISS index size does not match vectors")
            if backend == "hnsw":
                self.index.hnsw.efSearch = max(ef_search, k)
            scores, ids = self.index.search(query, k)
            best_ids, best_scores = ids[0], scores[0]
        results = []
        for vector_id, score in zip(best_ids, best_scores):
            if vector_id < 0:
                continue
            row = self.db.execute("SELECT * FROM chunks WHERE vector_id = ?", (int(vector_id),)).fetchone()
            if row is None:
                raise ValueError("Missing chunk metadata")
            results.append(dict(row, cosine_similarity=float(score), cosine_distance=float(1 - score)))
        return results
