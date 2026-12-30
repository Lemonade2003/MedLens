"""Pool tests use real retrieval routes over tiny local indexes and synthetic questions."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from medlens.benchmark.pooling import build_pool, build_pool_with_audit
from medlens.retrieval.bm25 import Index, fit
from medlens.retrieval.query import build_query
from medlens.vectorstore.store import create_store


class TinyEmbeddings(Embeddings):
    def __init__(self):
        self.calls = []

    def embed_query(self, text):
        self.calls.append(text)
        return [0.0, 1.0] if text == "改写句" else [1.0, 0.0]

    def embed_documents(self, texts):
        vectors = {"原句": [1, 0], "近似句": [3, 0], "另一句": [0, 1], "关键词": [0, 1]}
        return [vectors.get(t, [-0.6, -0.8]) for t in texts]


def _doc(key, text, source="lab", collection="local"):
    return Document(
        id=key,
        page_content=text,
        metadata={
            "source_id": source,
            "collection": collection,
            "context_header": text,
            "parent_id": key,
        },
    )


class PoolTests(unittest.TestCase):
    def setUp(self):
        docs = [
            _doc("raw", "原句"),
            _doc("opt", "关键词"),
            _doc("seed", "直接胆红素"),
            _doc("section", "直接胆红素测定"),
            _doc("term", "DBIL", "other"),
            _doc("confusable", "间接胆红素"),
            _doc("out", "直接胆红素参考值", "outside", "external"),
            _doc("noise", "notdbil"),
        ]
        tokens = [d.page_content.split() for d in docs]
        index = Index(fit(tokens), docs, str.split, list(map(len, tokens)), {})
        self.embeddings = TinyEmbeddings()
        store = create_store(docs, self.embeddings)
        self.load_index = self.enterContext(
            patch("medlens.benchmark.pooling.load_index", return_value=index)
        )
        self.load_store = self.enterContext(
            patch("medlens.benchmark.pooling.load_store", return_value=store)
        )
        self.enterContext(patch("medlens.retrieval.query.chat", side_effect=AssertionError("network")))
        self.enterContext(
            patch("medlens.retrieval.query.resolve_filters", return_value={"collection": "local"})
        )
        self.enterContext(
            patch(
                "medlens.benchmark.pooling.resolve_term",
                side_effect=lambda name: SimpleNamespace(original=name, expansions=["DBIL"]),
            )
        )
        self.queries = [
            {
                "id": f"P0{i}",
                "question": q,
                "entity": "直接胆红素",
                "intent": "purpose",
                "seed_chunk_id": "seed",
            }
            for i, q in enumerate(["原句", "近似句", "另一句"], 1)
        ]
        self.plans = {
            q["id"]: build_query(q["question"], offline=True).model_copy(
                update={"sparse_query": "关键词", "dense_query": "改写句", "mode": "structured"}
            )
            for q in self.queries
        }

    def test_pool_merges_ranks_and_labels_only_the_origin_of_extra_candidates(self):
        rows = build_pool(self.queries[:1], self.plans, depth=1)
        self.assertEqual(json.loads(json.dumps(rows, allow_nan=False)), rows)
        self.assertTrue(all(set(row) == {"query_id", "chunk_id", "provenance"} for row in rows))
        entries = {row["chunk_id"]: row["provenance"] for row in rows}
        self.assertEqual(len(rows), len(entries))
        self.assertEqual(entries["raw"], {"raw_bm25": 1, "raw_faiss": 1})
        self.assertEqual(entries["opt"], {"opt_bm25": 1, "opt_faiss": 1})
        self.assertEqual(entries["seed"], {"seed": True})
        self.assertNotIn("noise", entries)
        for key, reason in (
            ("section", "other_section"),
            ("term", "same_term"),
            ("confusable", "related_term"),
            ("out", "source_mismatch"),
        ):
            self.assertEqual(entries[key], {"extra": True, "extra_reason": reason})
        self.assertEqual(self.embeddings.calls, ["原句", "改写句"])

    def test_seed_already_present_and_nearest_question_audit_preserve_all_questions(self):
        self.queries[0]["seed_chunk_id"] = "raw"
        rows, audit = build_pool_with_audit(self.queries, self.plans)
        self.load_index.assert_called_once()
        self.load_store.assert_called_once()
        self.assertEqual(len({(r["query_id"], r["chunk_id"]) for r in rows}), len(rows))
        self.assertEqual({r["query_id"] for r in rows}, {"P01", "P02", "P03"})
        self.assertEqual([a["query_id"] for a in audit], ["P01", "P02", "P03"])
        self.assertEqual([a["nearest_query_id"] for a in audit], ["P02", "P01", "P01"])
        self.assertEqual([a["cosine"] for a in audit], [1.0, 1.0, 0.0])
        self.assertEqual([a["flagged"] for a in audit], [True, True, False])
        entries = {row["chunk_id"]: row["provenance"] for row in rows if row["query_id"] == "P01"}
        self.assertEqual(entries["raw"], {"raw_bm25": 1, "raw_faiss": 1, "opt_faiss": 2, "seed": True})
        self.assertEqual(entries["out"], {"extra": True, "extra_reason": "source_mismatch"})
        json.dumps(audit, allow_nan=False)

    def test_missing_or_misaligned_inputs(self):
        q = self.queries[0]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            build_pool([q, q], self.plans)
        with self.assertRaisesRegex(ValueError, "Depth"):
            build_pool([q], self.plans, depth=0)
        self.load_index.assert_not_called()
        with self.assertRaisesRegex(ValueError, "unknown seed"):
            build_pool([{**q, "seed_chunk_id": "missing"}], self.plans)
        with self.assertRaisesRegex(ValueError, "wrong question"):
            build_pool([q], {"P01": self.plans["P02"]})
        with self.assertRaisesRegex(ValueError, "different source"):
            build_pool([q], {"P01": self.plans["P01"].model_copy(update={"filters": {}})})
        self.assertEqual(self.embeddings.calls, [])
