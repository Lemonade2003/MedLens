"""Greedy selection over the *existing* cross-encoder ranking and stored FAISS vectors."""

from dataclasses import dataclass
from math import isfinite
from numbers import Real

import numpy as np
from langchain_core.documents import Document

from medlens.loading.base import require


def validate_weight(value):
    require(
        isinstance(value, Real) and not isinstance(value, bool) and isfinite(value) and 0 <= value <= 1,
        "MMR lambda must be a finite number in [0,1]",
    )
    return float(value)


class VectorLookup:
    """Reverse LangChain's FAISS row map once per loaded store. No model calls."""

    def __init__(self, store):
        self.index = store.index
        mapping = store.index_to_docstore_id
        self.rows = {key: i for i, key in mapping.items()}
        n = self.index.ntotal
        require(
            len(self.rows) == len(mapping) == n and set(mapping) == set(range(n)), "Invalid FAISS ID map"
        )

    def read(self, ids):
        require(all(i in self.rows for i in ids), "Missing FAISS row for candidate")
        positions = np.array([self.rows[i] for i in ids], dtype=np.int64)
        return self.index.reconstruct_batch(positions)


@dataclass(frozen=True)
class Slate:
    """Index i is the zero-based original rerank position, never a label or FAISS row."""

    docs: tuple[Document, ...]
    relevance: np.ndarray
    cosine: np.ndarray

    @classmethod
    def prepare(cls, hits, lookup):
        docs = tuple(hits)
        ids = [d.id for d in docs]
        require(all(ids) and len(set(ids)) == len(ids), "Expected distinct chunk IDs")
        reranks = [d.metadata["rerank"] for d in docs]
        raw = np.asarray([r["score"] for r in reranks], dtype=np.float64)
        require(
            all(r["rank"] == k for k, r in enumerate(reranks, 1))
            and np.isfinite(raw).all()
            and np.all(raw[:-1] >= raw[1:]),
            "Expected sorted, finite rerank logits",
        )
        if not docs:
            return cls(docs, raw, np.empty((0, 0)))
        vectors = np.asarray(lookup.read(ids), dtype=np.float64)
        require(
            vectors.ndim == 2
            and len(vectors) == len(ids)
            and np.allclose(np.linalg.norm(vectors, axis=1), 1, rtol=0, atol=1e-5),
            "Expected unit FAISS vectors",
        )
        relevance = np.exp(-np.logaddexp(0.0, -raw))
        return cls(docs, relevance, np.clip(vectors @ vectors.T, -1.0, 1.0))

    def select(self, weight, *, k=None):
        """Keep the top hit, then subtract similarity to the closest selected passage."""
        w = validate_weight(weight)
        n = len(self.docs)
        require(k is None or type(k) is int and k >= 0, "Invalid selection depth")
        limit = n if k is None else min(k, n)
        remaining = list(range(n))
        selected = []
        result = []
        while len(selected) < limit:
            if not selected:
                pos = 0
                near = None
                penalty = 0.0
            else:
                # Remaining indices retain rerank order. First maximum breaks exact ties.
                sims = self.cosine[np.ix_(remaining, selected)]
                utility = w * self.relevance[remaining] - (1 - w) * sims.max(axis=1)
                # At lambda=1 preserve exact logit order even at sigmoid saturation.
                pos = 0 if w == 1 else int(np.argmax(utility))
                near = selected[int(np.argmax(sims[pos]))]
                penalty = float(self.cosine[remaining[pos], near])
            i = remaining.pop(pos)
            doc = self.docs[i]
            rel = float(self.relevance[i])
            info = {
                "rank": len(selected) + 1,
                "lambda": w,
                "relevance": rel,
                "max_cosine": penalty,
                "closest": self.docs[near].id if near is not None else None,
                "score": w * rel - (1 - w) * penalty,
            }
            result.append(doc.model_copy(update={"metadata": {**doc.metadata, "mmr": info}}))
            selected.append(i)
        return result
