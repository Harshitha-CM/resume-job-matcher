"""FAISS-backed evidence retrieval over resume chunks."""
from __future__ import annotations
from dataclasses import dataclass
import faiss
import numpy as np


@dataclass
class Hit:
    chunk: str
    score: float


class ResumeIndex:
    def __init__(self, chunks: list[str], embedder) -> None:
        self.chunks, self.embedder = chunks, embedder
        vecs = embedder.embed(chunks)
        self.index = faiss.IndexFlatIP(vecs.shape[1])  # inner product on unit vectors == cosine
        self.index.add(vecs)

    def search(self, queries: list[str], k: int = 3) -> list[list[Hit]]:
        k = max(1, min(k, len(self.chunks)))
        scores, ids = self.index.search(self.embedder.embed(queries), k)
        return [[Hit(self.chunks[i], float(s)) for s, i in zip(row_s, row_i) if i >= 0] for row_s, row_i in zip(scores, ids)]
