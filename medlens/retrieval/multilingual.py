"""Offline bilingual retrieval experiments on the existing BM25S and FAISS snapshots.

The caller supplies a translation of the question, never a translation of the answer.
The four arms separate medical term expansion (A) and English query routes (B).
"""

import re
import unicodedata
from collections import defaultdict
from copy import deepcopy
from math import fsum

from langchain_core.documents import Document

from medlens.vectorstore.store import load_store

from .bm25 import load_index
from .fusion import fuse
from .query import MedicalQuery
from .rerank import Scorer, rerank
from .routes import retrieve


def _normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _append(query, terms):
    """Keep the original query verbatim; e.g. 'ALT' inside 'health' is not a match."""
    for term in terms:
        pattern = r"(?<![a-z0-9])" + re.escape(_normalize(term)) + r"(?![a-z0-9])"
        if not re.search(pattern, _normalize(query)):
            query += " " + term
    return query


def prepare(plan: MedicalQuery, translation: dict, arm: str) -> dict[str, str]:
    """base: Chinese plan. A: add terms. B: add English routes. C: both."""
    if arm not in ("base", "A", "B", "C"):
        raise ValueError("Unknown retrieval arm")
    sparse, dense = plan.sparse_query, plan.dense_query
    if arm in ("A", "C"):
        terms = []
        for entry in translation["terms"]:
            zh, en = entry["zh"], entry["en"].strip()
            if not zh.strip() or zh not in plan.original_query or not en:
                raise ValueError("Invalid or ungrounded translation term")
            terms.append(en)
        sparse, dense = _append(sparse, terms), _append(dense, terms)
    result = {"zh_bm25": sparse, "zh_dense": dense}
    if arm in ("B", "C"):
        english = translation["english"]
        if not english.strip():
            raise ValueError("Empty English question")
        result.update(en_bm25=english, en_dense=english)
    return result


def _positive(k):
    if type(k) is not int or k < 1:
        raise ValueError("Expected a positive integer depth")


def recall(plan, translation, arm, *, bm25, store, k=10, cache=None) -> dict[str, list[Document]]:
    """Reuse a caller's per-question cache across arms, keeping source restrictions intact."""
    _positive(k)
    queries = prepare(plan, translation, arm)
    routes = {}
    for lang in ("zh", "en"):
        lexical, semantic = f"{lang}_bm25", f"{lang}_dense"
        if lexical not in queries:
            continue
        sparse, dense = queries[lexical], queries[semantic]
        key = (sparse, dense, tuple(sorted(plan.filters.items())), k, id(bm25), id(store))
        if cache is not None and key in cache:
            pair = cache[key]
        else:
            variant = plan.model_copy(update={"sparse_query": sparse, "dense_query": dense})
            pair = retrieve(variant, k=k, bm25=bm25, store=store)
            if cache is not None:
                cache[key] = pair
        # Leave the native 'bm25' / 'faiss' score fields and the cached objects untouched.
        routes[lexical] = deepcopy(pair["bm25"]) if cache is not None else pair["bm25"]
        routes[semantic] = deepcopy(pair["faiss"]) if cache is not None else pair["faiss"]
    return routes


def fuse_multi(routes: dict[str, list[Document]], *, k=10, c=60) -> list[Document]:
    """Equal route weights. Count the first occurrence per route and merge before cutting."""
    _positive(k)
    if type(c) is not int or c < 0:
        raise ValueError("c must be a non-negative integer")
    if routes.keys() == {"zh_bm25", "zh_dense"}:
        return fuse({"bm25": routes["zh_bm25"], "faiss": routes["zh_dense"]}, k=k, c=c)

    docs = {}
    ranks = defaultdict(dict)
    for route in sorted(routes):
        for pos, doc in enumerate(routes[route], 1):
            key = doc.id
            if not key or not key.strip():
                raise ValueError(f"Missing Document.id at {route} rank {pos}")
            if docs.setdefault(key, doc).page_content != doc.page_content:
                raise ValueError(f"Conflicting page_content for Document.id {key!r}")
            ranks[key].setdefault(route, pos)
    contributions = {
        key: {route: 1 / (c + pos) for route, pos in positions.items()}
        for key, positions in ranks.items()
    }
    scores = {key: fsum(parts.values()) for key, parts in contributions.items()}
    order = sorted(docs, key=lambda key: (-scores[key], min(ranks[key].values()), key))
    results = []
    for i, key in enumerate(order[:k], 1):
        hit = docs[key].model_copy(deep=True)
        hit.metadata["rrf"] = {
            "rank": i,
            "score": scores[key],
            "contributions": contributions[key],
            "ranks": ranks[key],
        }
        results.append(hit)
    return results


def search(
    plan: MedicalQuery,
    translation: dict,
    arm: str,
    *,
    bm25=None,
    store=None,
    scorer: Scorer | None = None,
    recall_k=10,
    fusion_k=10,
    k=5,
    c=60,
    cache=None,
) -> list[Document]:
    """Score only fused candidates against the original question, regardless of arm."""
    for depth in (recall_k, fusion_k, k):
        _positive(depth)
    if k > fusion_k:
        raise ValueError("k must not exceed fusion_k")
    routes = recall(
        plan,
        translation,
        arm,
        k=recall_k,
        cache=cache,
        bm25=load_index() if bm25 is None else bm25,
        store=load_store() if store is None else store,
    )
    return rerank(plan.original_query, fuse_multi(routes, k=fusion_k, c=c), k=k, scorer=scorer)
