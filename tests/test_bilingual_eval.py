"""Tests for changes to the rank of exactly the same piece of evidence."""

import unittest

from medlens.benchmark.bilingual_eval import changes
from medlens.benchmark.bilingual_run import validate_scores


class EvidenceChanges(unittest.TestCase):
    def test_moves_and_boundary(self):
        def doc(grade, lang, a, b):
            return {"grade": grade, "language": lang, "ranks": {"zh": a, "en": b}}

        records = [
            doc(2, "en", 8, 1),
            doc(2, "en", 1, 6),
            doc(2, "en", 5, 5),
            doc(1, "en", 6, 3),
            doc(2, "zh", 2, 5),
        ]
        self.assertEqual(
            changes(records, "en", "en"),
            {
                "n": 3,
                "mean": 4,
                "top1": 1,
                "top5": 2,
                "up": 1,
                "same": 1,
                "down": 1,
                "in5": 1,
                "out5": 1,
            },
        )

    def test_frozen_order_and_score_integrity(self):
        from unittest.mock import patch

        prior = [
            {
                "id": "p",
                "arms": {"B": {"runs": {"rerank": [{"id": "b", "score": 2}, {"id": "a", "score": 1}]}}},
            }
        ]
        item = {"id": "p", "ids": ["a", "b"]}
        scores = {**item, "zh": [1, 2], "en": [0, 1]}
        with patch("medlens.benchmark.bilingual_run.jsonl", return_value=prior):
            validate_scores([scores], [item])
            for diff in [{"en": [1]}, {"zh": [1.5, 2]}, {"ids": ["b", "a"]}, {"en": [1, float("inf")]}]:
                with self.assertRaises(ValueError):
                    validate_scores([{**scores, **diff}], [item])
