"""Synthetic cross-language comparisons. No models and no calls to external services."""

import unittest
from types import SimpleNamespace

from medlens.benchmark.cross_eval import ZH, augment, measure, summarize, validate_arm


class CrossEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.docs = {k: SimpleNamespace(metadata={"scope": "a"}, page_content="Evidence") for k in "abc"}

    def test_no_overwrite_or_missing_grade(self):
        labels, notes = {"q": {"a": 1}}, {("q", "a"): {"score": 1}}
        expected = {("q", "a"), ("q", "b")}
        good = {"query_id": "q", "chunk_id": "b", "score": 2, "quote": "Evidence", "reason": "test"}
        for items in ([], [good, good], [dict(good, chunk_id="a")], [dict(good, quote="made up")]):
            with self.assertRaises(ValueError):
                augment(labels, notes, items, expected, self.docs)
        self.assertEqual(len(notes), 1)
        augment(labels, notes, [good], expected, self.docs)
        self.assertEqual(labels["q"], {"a": 1, "b": 2})

    def test_shared_denominator_and_probes(self):
        labels = {"a": 1, "b": 2, "c": 2}
        stages = {"union": {"a", "b", "c"}, "rrf": ["a", "b"], "rerank": ["b", "a"]}
        metrics = measure(stages, labels, {"b", "c"}, {"b"})
        self.assertEqual(metrics["union"]["found"], 2)
        self.assertNotIn("mrr", metrics["union"])
        self.assertEqual(metrics["rrf"]["1"]["probe"], 0)
        self.assertEqual(metrics["rerank"]["1"]["probe"], 1)
        self.assertEqual(metrics["rerank"]["1"]["recall"], 0.5)
        second = measure(stages, {"a": 0, "b": 2, "c": 0}, set(), set())
        group = summarize([metrics, second])
        self.assertEqual(group["rerank"]["1"]["recall"], 0.75)
        self.assertEqual(group["rerank"]["1"]["probe"], 1)
        self.assertEqual(group["union"]["en"], 2)
        self.assertEqual(group["union"]["found"], 3)

    def test_repeated_route_hit_and_moved_doc(self):
        b = [{"id": "b", "score": 1}]
        arm = {
            "queries": dict.fromkeys(ZH, "query"),
            "runs": {
                **dict.fromkeys(ZH, b),
                "rrf": [{"id": "b", "score": 2 / 61}],
                "rerank": b,
            },
        }
        self.assertEqual(validate_arm(arm, ZH, self.docs, {})["union"], {"b"})
        with self.assertRaises(ValueError):
            validate_arm(arm, ZH, self.docs, {"scope": "other"})
        arm["runs"]["rerank"] = [{"id": "a", "score": 1}]
        with self.assertRaises(ValueError):
            validate_arm(arm, ZH, self.docs, {})
