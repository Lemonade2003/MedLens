"""Spot tests for the test split's safeguards and paired comparisons."""

import unittest

from medlens.benchmark.release50_eval import paired
from medlens.benchmark.release50_merge import checked_vote


class ReleaseTests(unittest.TestCase):
    def test_only_positive_votes_have_evidence(self):
        text = "AB 12: observed sample"
        self.assertEqual(checked_vote([2, "说明", "AB 12"], text), (2, "说明", "AB 12"))
        self.assertEqual(checked_vote([0, "无关", ""], text)[0], 0)
        for item in ([2, "明确", "wrong"], [1, "", "AB"], [0, "无关", "AB"], [3, "无关", ""]):
            with self.assertRaises(ValueError):
                checked_vote(item, text)

    def test_compare_the_same_topics(self):
        items = [
            {"metrics": {"5": {"zh": {"hit": a}, "en": {"hit": b}}}}
            for a, b in ((1, 1), (1, 0), (0, 1), (0, 0))
        ]
        stats = paired(items, "hit", "en", "zh", 400)
        self.assertEqual((stats["better"], stats["worse"], stats["same"]), (1, 1, 2))
        self.assertEqual(stats["delta"], 0)
        self.assertLess(stats["lower"], 0)
        self.assertGreater(stats["upper"], 0)
        self.assertEqual(paired(items, "hit", "en", "zh", 400), stats)
        null = paired(items, "hit", "zh", "zh", 400)
        self.assertEqual((null["lower"], null["upper"]), (0, 0))
