"""LangChain retriever over the existing BM25S and FAISS snapshots."""

from functools import cached_property
from typing import Literal

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import Field, model_validator

from medlens.vectorstore.store import load_store

from .bm25 import load_index
from .fusion import fuse
from .query import MedicalQuery, build_query
from .rerank import BGEReranker, rerank
from .routes import retrieve


class MedicalHybridRetriever(BaseRetriever):
    """Use invoke(question) or search(plan) to reuse an already parsed question."""

    stage: Literal["rrf", "rerank"] = "rerank"
    recall_k: int = Field(default=10, ge=1, le=100, strict=True)
    fusion_k: int = Field(default=10, ge=1, le=200, strict=True)
    k: int = Field(default=5, ge=1, le=100, strict=True)
    c: int = Field(default=60, ge=0, strict=True)
    offline: bool = True
    expand: bool = True

    @model_validator(mode="after")
    def _validate_limits(self):
        if self.stage == "rerank" and self.k > self.fusion_k:
            raise ValueError("TopK must not exceed FusionK")
        if self.candidate_limit > 2 * self.recall_k:
            raise ValueError("RRF output limit cannot exceed twice RecallK")
        return self

    @property
    def candidate_limit(self):
        return self.fusion_k if self.stage == "rerank" else self.k

    @cached_property
    def bm25(self):
        return load_index()

    @cached_property
    def store(self):
        return load_store()

    @cached_property
    def scorer(self):
        return BGEReranker()

    def search(self, plan: MedicalQuery) -> list[Document]:
        routes = retrieve(plan, k=self.recall_k, bm25=self.bm25, store=self.store)
        candidates = fuse(routes, k=self.candidate_limit, c=self.c)
        if self.stage == "rrf" or not candidates:
            return candidates
        return rerank(plan.original_query, candidates, k=self.k, scorer=self.scorer)

    def _get_relevant_documents(self, query: str, *, run_manager) -> list[Document]:
        return self.search(build_query(query, expand=self.expand, offline=self.offline))
