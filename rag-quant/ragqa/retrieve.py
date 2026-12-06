"""Sparse (BM25), dense (pluggable embedder) and hybrid (reciprocal rank fusion) retrieval."""
from __future__ import annotations
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi

from .textutil import tokenize
from .types import Chunk


class BM25Retriever:
    name = "bm25"

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.index_text) for c in chunks])

    def rank(self, query: str, k: int = 20) -> list[tuple[int, float]]:
        toks = tokenize(query)
        if not toks:
            return []
        scores = self.bm25.get_scores(toks)
        order = np.argsort(-scores, kind="stable")[:k]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]


# ---- embedders -------------------------------------------------------------------------

class LSAEmbedder:
    """Offline stand-in for a neural embedder: TF-IDF followed by truncated SVD
    (latent semantic analysis). Captures co-occurrence between terms, not just exact
    matches, and needs no model download."""
    name = "lsa"

    def __init__(self, n_components: int = 64):
        self.n_components = n_components

    def fit(self, texts: list[str]):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None,
                                   sublinear_tf=True, ngram_range=(1, 2), min_df=1)
        X = self.vec.fit_transform(texts)
        n = max(2, min(self.n_components, X.shape[0] - 1, X.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=n, random_state=0).fit(X)
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        Z = self.svd.transform(self.vec.transform(texts))
        return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)


class SentenceTransformerEmbedder:
    """Neural embedder from M2 (bge-small-en-v1.5). Needs `pip install sentence-transformers`
    and internet access the first time (downloads the model)."""
    name = "bge"

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model)
        self.query_prefix = "Represent this sentence for searching relevant passages: "

    def fit(self, texts):
        return self

    def encode(self, texts, is_query: bool = False):
        if is_query:
            texts = [self.query_prefix + t for t in texts]
        return np.asarray(self.model.encode(texts, normalize_embeddings=True))


def make_embedder(kind: str):
    if kind == "lsa":
        return LSAEmbedder()
    if kind == "bge":
        return SentenceTransformerEmbedder()
    raise ValueError(f"unknown embedder {kind!r} (use 'lsa' or 'bge')")


class DenseRetriever:
    name = "dense"

    def __init__(self, chunks: list[Chunk], embedder):
        self.chunks, self.embedder = chunks, embedder
        texts = [c.index_text for c in chunks]
        embedder.fit(texts)
        self.matrix = embedder.encode(texts)

    def _q(self, query: str) -> np.ndarray:
        try:
            return self.embedder.encode([query], is_query=True)[0]
        except TypeError:
            return self.embedder.encode([query])[0]

    def rank(self, query: str, k: int = 20) -> list[tuple[int, float]]:
        sims = self.matrix @ self._q(query)
        order = np.argsort(-sims, kind="stable")[:k]
        return [(int(i), float(sims[i])) for i in order]


def rrf_fuse(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal rank fusion: score(d) = sum over lists of 1 / (k + rank). Uses ranks only,
    so BM25 scores and cosine similarities never need to be put on one scale."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for r, idx in enumerate(ranking, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + r)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


@dataclass
class Retrieved:
    chunk: Chunk
    score: float


class Retriever:
    """Facade: mode is 'bm25', 'dense' or 'hybrid'."""

    def __init__(self, chunks: list[Chunk], mode: str = "hybrid", embedder: str = "lsa",
                 k_each: int = 20):
        if mode not in ("bm25", "dense", "hybrid"):
            raise ValueError("mode must be bm25, dense or hybrid")
        self.chunks, self.mode, self.k_each = chunks, mode, k_each
        self.bm25 = BM25Retriever(chunks) if mode in ("bm25", "hybrid") else None
        self.dense = DenseRetriever(chunks, make_embedder(embedder)) if mode in ("dense", "hybrid") else None

    def search(self, query: str, k: int = 5) -> list[Retrieved]:
        if self.mode == "bm25":
            ranked = self.bm25.rank(query, self.k_each)
        elif self.mode == "dense":
            ranked = self.dense.rank(query, self.k_each)
        else:
            lists = [[i for i, _ in self.bm25.rank(query, self.k_each)],
                     [i for i, _ in self.dense.rank(query, self.k_each)]]
            ranked = rrf_fuse([l for l in lists if l])
        return [Retrieved(self.chunks[i], s) for i, s in ranked[:k]]
