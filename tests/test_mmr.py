"""No model calls. Check the FAISS -> greedy selection -> context handoff."""

import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import faiss
import numpy as np
from langchain_core.documents import Document

from medlens.qa import generation, pipeline
from medlens.qa.context import build_context
from medlens.retrieval.mmr import Slate, VectorLookup


def store():
    index = faiss.IndexFlatIP(2)
    # FAISS row numbers deliberately do not match reranker positions.
    index.add(np.array([[0, 1], [1, 0], [0, 1], [1, 0]], dtype="float32"))
    return SimpleNamespace(index=index, index_to_docstore_id={0: "c", 1: "a", 2: "d", 3: "b"})


def docs():
    return [
        Document(
            id=i,
            page_content="full " + i,
            metadata={"rerank": {"rank": n, "score": v}, "rrf": {"rank": n, "ranks": {"zh_dense": n}}},
        )
        for n, (i, v) in enumerate(zip("abcd", (3, 2, 1, 0)), 1)
    ]


class MMRTests(TestCase):
    def setUp(self):
        self.hits = docs()
        self.lookup = VectorLookup(store())
        self.slate = Slate.prepare(self.hits, self.lookup)

    def test_weight_endpoints_and_short_slate(self):
        self.assertEqual([d.id for d in self.slate.select(1)], list("abcd"))
        self.assertEqual([d.id for d in self.slate.select(0)], list("acbd"))
        self.assertEqual(self.slate.select(0, k=0), [])
        self.assertEqual(Slate.prepare([], self.lookup).select(0.2), [])
        self.assertEqual(len(Slate.prepare(self.hits[:2], self.lookup).select(0.6, k=5)), 2)

    def test_exact_values_and_max_over_all_prior_picks(self):
        chosen = self.slate.select(0.5)
        self.assertEqual([d.id for d in chosen], list("acbd"))
        self.assertEqual(chosen[1].metadata["mmr"]["rank"], 2)
        self.assertAlmostEqual(chosen[1].metadata["mmr"]["score"], 0.5 / (1 + np.exp(-1)))
        self.assertEqual(chosen[2].metadata["mmr"]["closest"], "a")
        self.assertEqual(chosen[3].metadata["mmr"]["closest"], "c")
        self.assertEqual(chosen[2].metadata["mmr"]["max_cosine"], 1)
        self.assertTrue(all("mmr" not in d.metadata for d in self.hits))
        self.assertEqual(chosen[1].metadata["rerank"]["rank"], 3)

    def test_validation(self):
        for value in (-1, 1.001, float("inf"), float("nan"), True, "0.5"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.slate.select(value)
        with self.assertRaises(ValueError):
            self.lookup.read(["unknown"])
        bad = store()
        bad.index_to_docstore_id[0] = "a"
        with self.assertRaises(ValueError):
            VectorLookup(bad)
        for bad_hits in (self.hits[::-1], self.hits[:1] * 2):
            with self.assertRaises(ValueError):
                Slate.prepare(bad_hits, self.lookup)
        self.hits[0].metadata["rerank"]["score"] = float("nan")
        with self.assertRaises(ValueError):
            Slate.prepare(self.hits, self.lookup)

    def test_full_context_in_selection_order(self):
        ctx = build_context("Q", self.slate.select(0.4), top_k=2)
        self.assertEqual([s["id"] for s in ctx["sources"]], ["a", "c"])
        self.assertEqual([s["ref"] for s in ctx["ranking"]], ["S1", "S2", "", ""])
        self.assertEqual(
            [r["text"] for r in json.loads(ctx["prompt"])["evidence"]], ["full a", "full c"]
        )
        self.assertNotIn("mmr", ctx["prompt"])
        self.assertNotIn("logit", ctx["prompt"])

    def test_live_path_is_opt_in_and_does_not_embed_again(self):
        engine = pipeline.Retriever()
        engine.store, engine.scorer, engine.bm25 = store(), object(), object()
        req = {
            "plan": {
                "original_query": "示例是什么？",
                "mode": "structured",
                "sparse_query": "示例",
                "dense_query": "示例是什么？",
                "intents": ["definition"],
                "entities": [],
                "filters": {},
                "qualifiers": [],
            },
            "english": "What is the sample?",
        }
        with (
            patch.object(pipeline, "search", return_value=self.hits),
            patch.object(generation, "plan_question", return_value=req) as plan,
            patch.object(generation, "generate", return_value={}),
        ):
            with self.assertRaises(ValueError):
                generation.ask("示例是什么？", engine=engine, mmr_lambda=2)
            plan.assert_not_called()
            old = generation.ask("示例是什么？", engine=engine)
            self.assertNotIn("mmr_lookup", engine.__dict__)
            new = generation.ask("示例是什么？", engine=engine, mmr_lambda=0)
        self.assertEqual(old["sources"][1]["id"], "b")
        self.assertEqual(new["sources"][1]["id"], "c")
        self.assertEqual(new["sources"][1]["mmr"]["lambda"], 0)
