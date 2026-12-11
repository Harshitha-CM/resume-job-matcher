"""Pluggable embedders. The default is fully local so the project runs with no API key."""
from __future__ import annotations
import os
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from .skills import canonicalize

_GENERIC = {
    "experience", "experienced", "years", "year", "strong", "ability", "knowledge", "skills", "skill",
    "working", "work", "build", "building", "built", "using", "use", "proficiency", "familiarity",
    "including", "etc", "team", "teams", "required", "preferred", "must", "plus", "develop", "developing",
    "developed", "design", "designing", "designed", "responsibilities", "excellent", "good", "solid",
    "hands", "understanding", "ideal", "candidate", "role", "company", "looking", "seeking",
}
_STOP = list(ENGLISH_STOP_WORDS | _GENERIC)


class TfidfEmbedder:
    """TF-IDF over skill-normalized text, L2-normalized so inner product == cosine similarity."""
    name = "tfidf"
    covered_threshold = 0.22

    def __init__(self) -> None:
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words=_STOP, token_pattern=r"(?u)\b[\w_]{2,}\b")

    def fit(self, corpus: list[str]) -> "TfidfEmbedder":
        self.vec.fit([canonicalize(t) for t in corpus])
        return self

    def embed(self, texts: list[str]) -> np.ndarray:
        m = self.vec.transform([canonicalize(t) for t in texts]).toarray().astype("float32")
        return np.ascontiguousarray(m)


class OpenAIEmbedder:
    name = "openai"
    covered_threshold = 0.45

    def __init__(self, model: str | None = None, client=None) -> None:
        if client is None:
            from openai import OpenAI
            client = OpenAI()
        self.client, self.model = client, model or os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")

    def fit(self, corpus: list[str]) -> "OpenAIEmbedder":
        return self

    def embed(self, texts: list[str]) -> np.ndarray:
        r = self.client.embeddings.create(model=self.model, input=texts)
        m = np.array([d.embedding for d in r.data], dtype="float32")
        m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-12
        return np.ascontiguousarray(m)


class SentenceTransformerEmbedder:
    name = "sbert"
    covered_threshold = 0.45

    def __init__(self, model: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model)

    def fit(self, corpus: list[str]) -> "SentenceTransformerEmbedder":
        return self

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.ascontiguousarray(self.model.encode(texts, normalize_embeddings=True).astype("float32"))


def get_embedder(name: str = "tfidf"):
    if name == "tfidf":
        return TfidfEmbedder()
    if name == "openai":
        return OpenAIEmbedder()
    if name == "sbert":
        return SentenceTransformerEmbedder()
    raise ValueError(f"unknown embedder {name!r} (choose tfidf | openai | sbert)")
