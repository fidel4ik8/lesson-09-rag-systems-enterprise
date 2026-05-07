"""
Retrievers with a uniform interface.

DenseRetriever — numpy brute-force cosine.
BM25Retriever — rank_bm25 over whitespace-tokenized text.
HybridRetriever — RRF fusion of dense + BM25.
"""
from __future__ import annotations

import re

import numpy as np
from rank_bm25 import BM25Okapi

import config


class DenseRetriever:
    """
    Brute-force cosine similarity over normalized embeddings.

    index() stores the (N, D) matrix and id list. search() does E @ q,
    picks top-K via argpartition, sorts those K. O(N) per query.
    """

    def __init__(self) -> None:
        self.embeddings: np.ndarray | None = None
        self.ids: list[str] = []

    def index(self, ids: list[str], embeddings: np.ndarray) -> None:
        assert len(ids) == embeddings.shape[0], "ids and embeddings length mismatch"
        self.ids = ids
        self.embeddings = embeddings  # assumed already L2-normalized

    def search(self, query_emb: np.ndarray, top_k: int) -> list[str]:
        sims = self.embeddings @ query_emb  # (N,)
        if top_k >= len(sims):
            order = np.argsort(-sims)
        else:
            part = np.argpartition(-sims, top_k)[:top_k]
            order = part[np.argsort(-sims[part])]
        return [self.ids[i] for i in order]

    def search_batch(self, query_embs: np.ndarray, top_k: int) -> list[list[str]]:
        """Optional batched path: one matmul for many queries. Used for sanity checks."""
        sims = self.embeddings @ query_embs.T  # (N, Q)
        results = []
        for q in range(sims.shape[1]):
            col = sims[:, q]
            if top_k >= len(col):
                order = np.argsort(-col)
            else:
                part = np.argpartition(-col, top_k)[:top_k]
                order = part[np.argsort(-col[part])]
            results.append([self.ids[i] for i in order])
        return results


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Retriever:
    """Lexical retrieval with BM25Okapi over whitespace-ish tokens."""

    def __init__(self) -> None:
        self.bm25: BM25Okapi | None = None
        self.ids: list[str] = []
        self.id_to_idx: dict[str, int] = {}

    def index(self, ids: list[str], texts: list[str]) -> None:
        assert len(ids) == len(texts)
        self.ids = ids
        self.id_to_idx = {did: i for i, did in enumerate(ids)}
        tokenized = [_tokenize(t) for t in texts]
        self.bm25 = BM25Okapi(tokenized)

    def search(self, query: str, top_k: int) -> list[str]:
        scores = self.bm25.get_scores(_tokenize(query))
        if top_k >= len(scores):
            order = np.argsort(-scores)
        else:
            part = np.argpartition(-scores, top_k)[:top_k]
            order = part[np.argsort(-scores[part])]
        return [self.ids[i] for i in order]

    def score_ids(self, query: str, doc_ids: list[str]) -> list[float]:
        """Return BM25 scores for the given doc_ids, in input order."""
        scores = self.bm25.get_scores(_tokenize(query))
        return [float(scores[self.id_to_idx[did]]) for did in doc_ids]


class HybridRetriever:
    """
    Reciprocal Rank Fusion of dense and BM25.

    score(d) = Σ 1 / (rrf_k + rank_i(d))
    where rank_i is doc d's position in retriever i's top list (1-indexed).
    Docs missing from a list contribute 0 from that list.
    """

    def __init__(self,
                 dense: DenseRetriever,
                 bm25: BM25Retriever,
                 dense_k: int = config.DENSE_K,
                 bm25_k: int = config.BM25_K,
                 rrf_k: int = config.RRF_K,
                 dense_weight: float = 1.0,
                 bm25_weight: float = 1.0) -> None:
        self.dense = dense
        self.bm25 = bm25
        self.dense_k = dense_k
        self.bm25_k = bm25_k
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight

    def search(self, query: str, query_emb: np.ndarray, top_k: int) -> list[str]:
        dense_top = self.dense.search(query_emb, self.dense_k)
        bm25_top = self.bm25.search(query, self.bm25_k)

        scores: dict[str, float] = {}
        for rank, doc_id in enumerate(dense_top, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + self.dense_weight / (self.rrf_k + rank)
        for rank, doc_id in enumerate(bm25_top, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + self.bm25_weight / (self.rrf_k + rank)

        ranked = sorted(scores.items(), key=lambda x: -x[1])
        return [doc_id for doc_id, _ in ranked[:top_k]]


class HybridRerankRetriever:
    """
    Dense gets the candidate pool; BM25 only re-ranks WITHIN it.

    Step 1 — dense returns top `pool_size` candidates (these are guaranteed
             to contain the relevant doc with high probability when
             dense recall@pool_size is good).
    Step 2 — BM25 scores those exact candidates (no outside docs).
    Step 3 — RRF fusion of (dense rank within pool, BM25 rank within pool).

    Bound: in the worst case where BM25 disagrees with dense, the fused top
    cannot be worse than dense's pool — the relevant doc, if present, stays
    a candidate.
    """

    def __init__(self,
                 dense: DenseRetriever,
                 bm25: BM25Retriever,
                 pool_size: int = config.DENSE_K,
                 rrf_k: int = config.RRF_K,
                 dense_weight: float = 1.0,
                 bm25_weight: float = 1.0) -> None:
        self.dense = dense
        self.bm25 = bm25
        self.pool_size = pool_size
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight

    def search(self, query: str, query_emb: np.ndarray, top_k: int) -> list[str]:
        candidates = self.dense.search(query_emb, self.pool_size)
        bm25_scores = self.bm25.score_ids(query, candidates)

        bm25_order = sorted(range(len(candidates)), key=lambda i: -bm25_scores[i])
        bm25_rank = {candidates[i]: r for r, i in enumerate(bm25_order, start=1)}

        fused: dict[str, float] = {}
        for r, doc_id in enumerate(candidates, start=1):
            d = self.dense_weight / (self.rrf_k + r)
            b = self.bm25_weight / (self.rrf_k + bm25_rank[doc_id])
            fused[doc_id] = d + b

        ranked = sorted(fused.items(), key=lambda x: -x[1])
        return [doc_id for doc_id, _ in ranked[:top_k]]
