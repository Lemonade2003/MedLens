"""In-memory reciprocal rank fusion, independent of snapshots and model downloads."""

import unittest
from copy import deepcopy

from langchain_core.documents import Document

from medlens.retrieval.fusion import fuse


def chunk(key, **metadata):
    return Document(id=key, page_content="same text", metadata=metadata)


class FusionTests(unittest.TestCase):
    def test_combine_before_truncation_and_preserve_both_explanations(self):
        sparse = {"rank": 2, "score": 0.02, "terms": {"marker": 0.02}, "row": 4}
        dense = {"rank": 2, "score": -0.1}
        routes = {
            "faiss": [chunk("b", faiss={"score": 1}), chunk("x", faiss=dense)],
            "bm25": [chunk("a", bm25={"score": 99}), chunk("x", source_id="lab", bm25=sparse)],
        }
        before = deepcopy(routes)
        (result,) = fuse(routes, k=1)
        self.assertEqual(result.id, "x")
        self.assertEqual(result.metadata["source_id"], "lab")
        self.assertEqual(result.metadata["bm25"], sparse)
        self.assertEqual(result.metadata["faiss"], dense)
        self.assertEqual(
            result.metadata["rrf"],
            {"rank": 1, "score": 2 / 62, "contributions": {"bm25": 1 / 62, "faiss": 1 / 62}},
        )
        result.metadata["bm25"]["terms"].clear()
        result.metadata["faiss"]["score"] = 1
        self.assertEqual(routes, before)

    def test_empty_and_single_routes(self):
        self.assertEqual(fuse({}), [])
        self.assertEqual(fuse({"bm25": [], "faiss": []}), [])
        for route in ("bm25", "faiss"):
            with self.subTest(route=route):
                docs = [chunk(str(i)) for i in range(12)]
                results = fuse({route: docs})
                self.assertEqual([d.id for d in results], [str(i) for i in range(10)])
                self.assertEqual(
                    results[-1].metadata["rrf"],
                    {"rank": 10, "score": 1 / 70, "contributions": {route: 1 / 70}},
                )

    def test_duplicate_uses_first_position_without_renumbering(self):
        docs = [chunk("x", bm25={"rank": 9}), chunk("x", bm25={"rank": 1}), chunk("y")]
        first, second = fuse({"bm25": docs, "faiss": []}, c=0)
        self.assertEqual(first.metadata["bm25"], {"rank": 9})
        self.assertEqual(first.metadata["rrf"]["contributions"], {"bm25": 1.0})
        self.assertEqual(second.metadata["rrf"]["score"], 1 / 3)

    def test_ties_by_best_rank_then_id(self):
        # z contributes 1/2, a contributes 1/3 + 1/6. b and c both rank first.
        routes = {
            "bm25": [chunk("c"), chunk("z"), chunk("a")],
            "faiss": [chunk(i) for i in ("b", "y", "d", "e", "f", "a")],
        }
        for order in (routes, dict(reversed(routes.items()))):
            results = fuse(order, c=0)
            self.assertEqual([d.id for d in results], ["b", "c", "y", "z", "a", "d", "e", "f"])

    def test_missing_id_and_inconsistent_text(self):
        for key in (None, "", "  "):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Document.id"):
                fuse({"bm25": [chunk(key)]})
        other = Document(id="x", page_content="different text")
        for routes in ({"bm25": [chunk("x"), other]}, {"bm25": [chunk("x")], "faiss": [other]}):
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                fuse(routes)

    def test_invalid_parameters(self):
        for kwargs in ({"k": 0}, {"k": 1.5}, {"k": True}, {"c": -1}, {"c": 0.5}, {"c": False}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                fuse({}, **kwargs)
        with self.assertRaises(ValueError):
            fuse({"typo": []})
