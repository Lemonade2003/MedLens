"""LangChain adapter over the local pre-tokenized BM25S snapshot."""

from collections import Counter
from typing import Literal

import numpy as np
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import Field

from .bm25 import OUTPUT, Index, load_index

FilterKey = Literal["collection", "source_id", "language", "organization"]


class MedicalBM25Retriever(BaseRetriever):
    index: Index = Field(exclude=True, repr=False)
    k: int = Field(default=10, ge=1)
    filters: dict[FilterKey, str] = Field(default_factory=dict)

    def matches(self, metadata: dict) -> bool:
        return all(metadata.get(key) == value for key, value in self.filters.items())

    @classmethod
    def from_local(cls, k=10, folder=OUTPUT):
        return cls(index=load_index(folder), k=k)

    def _get_relevant_documents(self, query: str, *, run_manager) -> list[Document]:
        tokens = self.index.tokenizer(query)
        scores = self.index.scores(tokens)
        # Stable tie break by input row, with no zero-score padding on OOV or short hit lists.
        candidates = np.flatnonzero(scores > 0)
        if self.filters:
            candidates = np.array(
                [i for i in candidates if self.matches(self.index.docs[i].metadata)], dtype=np.intp
            )
        rows = candidates[np.argsort(-scores[candidates], kind="stable")[: self.k]]
        explanations = {int(i): {} for i in rows}
        for term, count in Counter(tokens).items():
            ids, weights = self.index.postings(term)
            for row, weight in zip(ids, weights, strict=True):
                if int(row) in explanations:
                    explanations[int(row)][term] = count * float(weight)
        results = []
        for rank, i in enumerate(rows, 1):
            doc = self.index.docs[i]
            info = {
                "row": int(i),
                "rank": rank,
                "score": float(scores[i]),
                "terms": explanations[int(i)],
            }
            results.append(doc.model_copy(update={"metadata": {**doc.metadata, "bm25": info}}))
        return results
