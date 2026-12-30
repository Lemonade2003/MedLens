"""Exercise both routes with small in-memory stores, without model downloads or snapshots."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from medlens.retrieval.bm25 import Index, fit
from medlens.retrieval.routes import retrieve
from medlens.vectorstore.store import create_store


class TinyEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [[0.6, 0.8] if "late" in text else [1.0, 0.0] for text in texts]

    def embed_query(self, text):
        return [1.0, 0.0] if text == "meaning" else [0.0, 1.0]


class RouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.filters = {"collection": "lab", "source_id": "abc", "organization": "NLM", "language": "en"}
        # Each higher-ranked document fails exactly one constraint. Only the last matches all.
        docs = [
            Document(id=f"{i}-{key}", page_content="marker", metadata={**cls.filters, key: "other"})
            for i in range(6)
            for key in cls.filters
        ]
        docs.append(Document(id="target", page_content="marker late", metadata=cls.filters))
        tokens = [doc.page_content.split() for doc in docs]
        cls.bm25 = Index(fit(tokens), docs, str.split, list(map(len, tokens)), {})
        cls.store = create_store(docs, TinyEmbeddings())

    def test_filters_before_top_k_on_both_routes(self):
        plan = SimpleNamespace(sparse_query="marker", dense_query="meaning", filters=self.filters)
        hits = retrieve(plan, k=1, bm25=self.bm25, store=self.store)
        self.assertEqual(set(hits), {"bm25", "faiss"})
        for route, docs in hits.items():
            self.assertEqual([d.id for d in docs], ["target"])
            self.assertEqual(docs[0].metadata[route]["rank"], 1)
        sparse = hits["bm25"][0].metadata["bm25"]
        self.assertEqual(sparse["row"], 24)
        self.assertAlmostEqual(sparse["terms"]["marker"], sparse["score"])
        self.assertAlmostEqual(hits["faiss"][0].metadata["faiss"]["score"], 0.6)
        self.assertEqual(self.store.docstore.search("target").metadata, self.filters)
        self.assertEqual(self.bm25.docs[-1].metadata, self.filters)

    def test_independent_queries_and_default_loaders(self):
        plan = SimpleNamespace(sparse_query="late", dense_query="meaning", filters={})
        with (
            patch("medlens.retrieval.routes.load_index", return_value=self.bm25),
            patch("medlens.retrieval.routes.load_store", return_value=self.store),
        ):
            hits = retrieve(plan, k=2)
        self.assertEqual([d.id for d in hits["bm25"]], ["target"])
        self.assertEqual(
            [d.metadata["faiss"] for d in hits["faiss"]],
            [{"rank": 1, "score": 1.0}, {"rank": 2, "score": 1.0}],
        )

    def test_no_relaxation_or_padding(self):
        plan = SimpleNamespace(sparse_query="marker", dense_query="meaning", filters={"language": "EN"})
        hits = retrieve(plan, bm25=self.bm25, store=self.store)
        self.assertEqual(hits, {"bm25": [], "faiss": []})
        plan.sparse_query = "unknown"
        plan.filters = self.filters
        hits = retrieve(plan, bm25=self.bm25, store=self.store)
        self.assertEqual(hits["bm25"], [])
        self.assertEqual([d.id for d in hits["faiss"]], ["target"])

    def test_reject_unsupported_filters(self):
        for filters in ({"lang": "en"}, {"language": {"$ne": "zh"}}):
            plan = SimpleNamespace(sparse_query="marker", dense_query="meaning", filters=filters)
            with self.assertRaises(ValueError):
                retrieve(plan, bm25=self.bm25, store=self.store)
