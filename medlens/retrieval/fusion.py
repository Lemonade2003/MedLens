"""Equal-weight reciprocal rank fusion of the two retrieval routes."""

from collections import defaultdict
from copy import deepcopy

from langchain_core.documents import Document


def fuse(routes: dict[str, list[Document]], *, k: int = 10, c: int = 60) -> list[Document]:
    """Fuse by chunk ID using one-based list positions, ignoring raw scores."""
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    if type(c) is not int or c < 0:
        raise ValueError("c must be a non-negative integer")
    if routes.keys() - {"bm25", "faiss"}:
        raise ValueError("Expected bm25 and/or faiss routes")

    docs: dict[str, Document] = {}
    ranks: dict[str, dict[str, int]] = defaultdict(dict)
    for route in ("bm25", "faiss"):
        for rank, doc in enumerate(routes.get(route, []), 1):
            key = doc.id
            if not key or not key.strip():
                raise ValueError(f"Missing Document.id at {route} rank {rank}")
            if docs.setdefault(key, doc).page_content != doc.page_content:
                raise ValueError(f"Conflicting page_content for Document.id {key!r}")
            # A duplicate consumes its original position but contributes only on first sight.
            ranks[key].setdefault(route, rank)

    contributions = {
        key: {route: 1 / (c + rank) for route, rank in positions.items()}
        for key, positions in ranks.items()
    }
    scores = {key: sum(parts.values()) for key, parts in contributions.items()}
    ordered = sorted(docs, key=lambda key: (-scores[key], min(ranks[key].values()), key))

    results = []
    for rank, key in enumerate(ordered[:k], 1):
        doc = docs[key].model_copy(deep=True)
        for route, position in ranks[key].items():
            hit = routes[route][position - 1]
            if route in hit.metadata:
                doc.metadata[route] = deepcopy(hit.metadata[route])
        doc.metadata["rrf"] = {"rank": rank, "score": scores[key], "contributions": contributions[key]}
        results.append(doc)
    return results
