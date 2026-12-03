"""Offset-preserving character chunkers, including embedding-based boundaries."""
import re
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Chunk:
    start: int
    end: int
    text: str


def validate(size, overlap):
    if size < 1 or overlap < 0 or overlap >= size:
        raise ValueError("Require size > 0 and 0 <= overlap < size")


def fixed(text, size=512, overlap=64):
    validate(size, overlap)
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        yield Chunk(start, end, text[start:end])
        if end == len(text):
            break
        start = end - overlap


def recursive_ends(text, size, offset=0, level=0):
    separators = (r"\n\s*\n", r"\n", r"[。！？.!?](?:\s+|(?=[^\x00-\x7f]))", r"\s+")
    if len(text) <= size or level == len(separators):
        return [offset + end for end in range(size, len(text), size)] + [offset + len(text)]
    ends = []
    start = 0
    for match in re.finditer(separators[level], text):
        ends.extend(recursive_ends(text[start:match.end()], size, offset + start, level + 1))
        start = match.end()
    if start < len(text):
        ends.extend(recursive_ends(text[start:], size, offset + start, level + 1))
    return ends


def boundary_chunks(text, boundaries, size, overlap):
    start = 0
    while start < len(text):
        limit = min(start + size, len(text))
        candidates = [end for end in boundaries if start + overlap < end <= limit]
        end = max(candidates) if candidates else limit
        if limit == len(text):
            end = limit
        yield Chunk(start, end, text[start:end])
        if end == len(text):
            break
        start = end - overlap


def split(text, method="fixed", size=512, overlap=64, client=None, semantic_threshold=0.65):
    validate(size, overlap)
    if not 0 <= semantic_threshold <= 1:
        raise ValueError("Semantic threshold must be between zero and one")
    if method == "fixed":
        yield from fixed(text, size, overlap)
        return
    if method == "recursive":
        yield from boundary_chunks(text, recursive_ends(text, size), size, overlap)
        return
    if method != "semantic" or client is None:
        raise ValueError("Semantic chunking requires an embedding client")
    if not text:
        return
    # Sentence delimiters stay in the source spans, preserving exact offsets.
    ends = [match.end() for match in re.finditer(r"[。！？.!?]+(?:\s*|$)|\n+", text)]
    if not ends or ends[-1] != len(text):
        ends.append(len(text))
    spans = []
    start = 0
    for end in sorted(set(ends)):
        for chunk in fixed(text[start:end], size, 0):
            spans.append((start + chunk.start, start + chunk.end))
        start = end
    vectors = client.embed([text[start:end] for start, end in spans])
    similarities = np.sum(vectors[:-1] * vectors[1:], axis=1)
    boundaries = [spans[i][1] for i, score in enumerate(similarities) if score < semantic_threshold]
    boundaries.append(len(text))
    # Semantic regions are split further when they exceed the hard size limit.
    start = 0
    for end in boundaries:
        region_start = max(0, start - overlap) if start else 0
        for chunk in fixed(text[region_start:end], size, overlap):
            yield Chunk(region_start + chunk.start, region_start + chunk.end, chunk.text)
        start = end
