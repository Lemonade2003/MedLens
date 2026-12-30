"""Small hand-computed examples; no model or benchmark files required."""

import unittest
from math import log2

from medlens.benchmark.rank_metrics import aggregate, evaluate, validate_ranking


class RankingMetrics(unittest.TestCase):
    def test_grade_one_contributes_only_to_ndcg(self):
        labels = {"a": 1, "b": 2, "c": 0, "d": 2}
        r = evaluate(["a", "b", "c"], labels, {"b"}, 3)
        self.assertEqual((r["hit"], r["recall"], r["mrr"], r["en"], r["found"]), (1, 0.5, 0.5, 1, 1))
        self.assertAlmostEqual(r["ndcg"], (1 + 2 / log2(3)) / (2 + 2 / log2(3) + 0.5))
        first = evaluate(["a", "b"], labels, {"b"}, 1)
        self.assertEqual((first["hit"], first["recall"], first["mrr"], first["ndcg"]), (0, 0, 0, 0.5))

    def test_short_and_empty_lists(self):
        for ranking, hit in [([], 0), (["a"], 1)]:
            r = evaluate(ranking, {"a": 2}, set(), 10)
            self.assertEqual(r["ndcg"], hit)
            self.assertEqual(r["hit"], hit)

    def test_macro_not_micro(self):
        a = evaluate(["x"], {"x": 2}, set(), 5)
        b = evaluate(["x"], {"x": 2, "y": 2, "z": 2}, {"x"}, 5)
        self.assertAlmostEqual(aggregate([a, b])["recall"], 2 / 3)
        self.assertEqual(aggregate([a, b])["found"], 2)
        self.assertEqual(aggregate([a, b])["en"], 1)

    def test_unknown_is_not_zero(self):
        for ranking in (["b"], ["a", "a"]):
            with self.assertRaises(ValueError):
                evaluate(ranking, {"a": 2}, set(), 5)
        with self.assertRaises(ValueError):
            evaluate(["a"], {"a": 1}, set(), 5)

    def test_ranking_guard(self):
        for scores in ([0.3, 0.4], [float("nan")], [float("inf")]):
            with self.assertRaises(ValueError):
                validate_ranking([{"id": str(i), "score": v} for i, v in enumerate(scores)])
        self.assertEqual(validate_ranking([{"id": "b", "score": -4.1}]), ["b"])
