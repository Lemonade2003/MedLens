"""Run a query plan against the two local snapshots, preserving each route's own scores."""

from typing import Protocol

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from medlens.vectorstore.store import load_store

from .bm25 import Index, load_index
from .retriever import MedicalBM25Retriever


class Plan(Protocol):
    sparse_query: str
    dense_query: str
    filters: dict[str, str]


def retrieve(
    plan: Plan, *, k: int = 5, bm25: Index | None = None, store: FAISS | None = None
) -> dict[str, list[Document]]:
    """Return up to k matches independently per route, with identical metadata constraints."""
    retriever = MedicalBM25Retriever(
        index=load_index() if bm25 is None else bm25, k=k, filters=plan.filters
    )
    sparse = retriever.invoke(plan.sparse_query)
    if store is None:
        store = load_store()
    # LangChain filters after searching. A matching chunk may be below its default 20 candidates.
    hits = store.similarity_search_with_score(
        plan.dense_query,
        k=retriever.k,
        filter=retriever.matches if retriever.filters else None,
        fetch_k=max(1, store.index.ntotal),
    )
    dense = []
    for rank, (doc, score) in enumerate(hits, 1):
        info = {"rank": rank, "score": float(score)}
        dense.append(doc.model_copy(update={"metadata": {**doc.metadata, "faiss": info}}))
    return {"bm25": sparse, "faiss": dense}
