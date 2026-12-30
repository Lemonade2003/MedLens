"""Offline pooling of four ranked lists plus ungraded candidates for independent review."""

import re
import unicodedata
from itertools import zip_longest

import numpy as np

from medlens.loading.base import require
from medlens.retrieval.bm25 import load_index
from medlens.retrieval.query import MedicalQuery, build_query
from medlens.retrieval.routes import retrieve
from medlens.retrieval.terms import resolve_term
from medlens.vectorstore.store import load_store


def _normalize(text):
    return unicodedata.normalize("NFKC", text).casefold()


def _patterns(entity, seed):
    """Use the screened dictionary for alternate labels, preserving ASCII word boundaries."""
    names = set()
    for label in [entity] if isinstance(entity, str) else entity:
        for part in re.split(r"[、，,（）()与和]", label):
            if part.strip():
                match = resolve_term(part.strip())
                names.update(_normalize(name) for name in (match.original, *match.expansions))
    require(names, "Missing pool entity")

    # Find confusable headings, e.g. 总胆红素 / 直接胆红素. Include English words
    # from an article title for a Chinese topic absent from the screened dictionary.
    stems = set()
    for name in names:
        for word in re.findall(r"[\u3400-\u9fff]{2,}", name):
            stems.update((word[:2], word[-2:], word[:3], word[-3:]))
    stems.difference_update(
        {"检测", "检验", "计数", "水平", "试验", "测定", "蛋白", "常规", "平均", "筛查"}
    )
    title = _normalize(seed.metadata.get("title", ""))
    stems.update(re.findall(r"[a-z]{5,}", title))
    stems.difference_update({"tests", "testing", "diagnosis", "clinical", "results", "niddk", "blood"})
    stems.difference_update(names)
    return _matcher(names), _matcher(stems) if stems else None


def _matcher(names):
    # Avoid matching ALT within health or direct within indirect.
    alternatives = []
    for name in sorted(names):
        left = r"(?<![a-z0-9])" if name[0].isascii() else ""
        right = r"(?![a-z0-9])" if name[-1].isascii() else ""
        alternatives.append(left + re.escape(name) + right)
    return re.compile("|".join(alternatives))


def _extras(entity, seed, filters, corpus, seen):
    """Only membership in the union matters. No route, score or rank influences sampling."""
    exact, related = _patterns(entity, seed)
    source = seed.metadata["source_id"]
    parent = seed.metadata["parent_id"]
    table = re.match(r".+:p\d+t\d+r(?=\d+$)", parent)
    groups = {"other_section": [], "same_term": [], "related_term": [], "source_mismatch": []}
    for doc, heading, text in corpus:
        if doc.id in seen:
            continue
        meta = doc.metadata
        in_scope = all(meta.get(k) == v for k, v in filters.items())
        headline = exact.search(heading)
        same_term = headline or exact.search(text)
        # An article can contain multiple relevant sections, while a manual can cover
        # hundreds of tests. For manuals only consider sibling rows in the same table.
        sibling = meta["source_id"] == source and meta["parent_id"] != parent
        article = meta["collection"] in {"medlineplus", "international_web"}
        same_table = table and meta["parent_id"].startswith(table[0])
        if sibling and in_scope and (same_term or article or same_table):
            reason = "other_section"
        elif same_term:
            reason = "same_term" if in_scope else "source_mismatch"
        elif related and related.search(heading):
            reason = "related_term" if in_scope else "source_mismatch"
        else:
            continue
        groups[reason].append((not same_term, not headline, doc.id, reason))

    # Prefer headings, then stable IDs. Interleave available reasons, without unrelated padding.
    outside = sorted(groups.pop("source_mismatch"))
    rounds = zip_longest(*(sorted(group) for group in groups.values()))
    inside = [item for row in rounds for item in row if item]
    for _, _, chunk_id, reason in inside[:4] + outside[:2]:
        yield chunk_id, {"extra": True, "extra_reason": reason}


def _nearest(queries, embeddings, threshold):
    """BGE-M3 cosine audit of original questions. Never filter or rewrite a question."""
    if len(queries) < 2:
        return []
    vectors = np.asarray(embeddings.embed_documents([q["question"] for q in queries]))
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    require(np.isfinite(norms).all() and (norms > 0).all(), "Invalid question embeddings")
    unit = vectors / norms
    scores = np.clip(unit @ unit.T, -1, 1)
    np.fill_diagonal(scores, -np.inf)
    return [
        {
            "query_id": queries[i]["id"],
            "nearest_query_id": queries[j]["id"],
            "cosine": float(scores[i, j]),
            "flagged": bool(scores[i, j] >= threshold),
        }
        for i, j in enumerate(scores.argmax(axis=1))
    ]


def _build(queries, plans, depth, threshold):
    require(type(depth) is int and depth > 0, "Depth must be a positive integer")
    require(len({q["id"] for q in queries}) == len(queries), "Duplicate query ID")
    if not queries:
        return [], []
    bm25, store = load_index(), load_store()
    docs = {doc.id: doc for doc in bm25.docs}
    corpus = [
        (doc, _normalize(doc.metadata["context_header"]), _normalize(doc.page_content))
        for doc in bm25.docs
    ]
    rows = []
    for query in queries:
        qid = query["id"]
        seed_id = query["seed_chunk_id"]
        require(seed_id in docs, f"{qid}: unknown seed {seed_id}")
        require(qid in plans, f"{qid}: missing query plan")
        raw = build_query(query["question"], offline=True)
        opt = plans[qid]
        require(raw.original_query == opt.original_query, f"{qid}: wrong question in plan")
        require(raw.filters == opt.filters, f"{qid}: different source filters")

        provenance = {}
        for label, plan in (("raw", raw), ("opt", opt)):
            hits = retrieve(plan, k=depth, bm25=bm25, store=store)
            for route, documents in hits.items():
                for rank, doc in enumerate(documents, 1):
                    require(doc.id in docs, f"{qid}: unknown candidate {doc.id}")
                    provenance.setdefault(doc.id, {}).setdefault(f"{label}_{route}", rank)

        # Annotator-only inputs enter after retrieval, including seeds missed by all four lists.
        provenance.setdefault(seed_id, {})["seed"] = True
        provenance.update(_extras(query["entity"], docs[seed_id], raw.filters, corpus, provenance))
        rows.extend(
            {"query_id": qid, "chunk_id": key, "provenance": provenance[key]}
            for key in sorted(provenance)
        )
    audit = [] if threshold is None else _nearest(queries, store.embeddings, threshold)
    return rows, audit


def build_pool(queries: list[dict], plans: dict[str, MedicalQuery], *, depth=15) -> list[dict]:
    """Return one JSON-compatible record per (query ID, chunk ID), without text or grades."""
    return _build(queries, plans, depth, None)[0]


def build_pool_with_audit(
    queries: list[dict], plans: dict[str, MedicalQuery], *, depth=15, threshold=0.92
) -> tuple[list[dict], list[dict]]:
    """Build the same pool and report the nearest other question, sharing one local BGE session."""
    require(-1 <= threshold <= 1, "Invalid cosine threshold")
    return _build(queries, plans, depth, threshold)
