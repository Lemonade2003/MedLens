"""Regression tests for v2, without models, indexes, or live credentials."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from medlens.benchmark import grade2
from medlens.benchmark.grade2 import decode, samples, score_group
from medlens.benchmark.publish2 import summarize


class V2Test(unittest.TestCase):
    def setUp(self):
        self.docs = [
            SimpleNamespace(
                id=f"id_{i}",
                page_content="正文 alpha beta 模拟",
                metadata={"organization": "ORG", "language": "en", "seed": True, "rank": 2},
            )
            for i in range(3)
        ]

    def test_strict_codes(self):
        got = decode({"items": [[3, 2, "完整", "alpha beta"], [1, 0], [2, 3]]}, self.docs, "fixture")
        self.assertEqual([r["score"] for r in got], [0, 0, 2])
        self.assertEqual([r["code"] for r in got], [0, 3, 2])
        self.assertEqual(got[2]["quote"], "alpha beta")

    def test_invalid_batch(self):
        for items in (
            [[1, 0], [2, 0]],
            [[1, 0], [2, 0], [2, 1]],
            [[1, 0], [2, 0], [3, True]],
            [[1, 0], [2, 0], [3, 1]],
            [[1, 4], [2, 3], [3, 0]],
        ):
            with self.subTest(items=items), self.assertRaises(ValueError):
                decode({"items": items}, self.docs, "fixture")

    def test_missing_quote_is_flagged(self):
        result = decode({"items": [[1, 1, "部分", "不存在"]]}, self.docs[:1], "fixture")
        self.assertTrue(result[0]["quote_review"])
        self.assertFalse(result[0]["quote"])

    def test_independent_payload(self):
        def stub(model, system, content, validate, **kwargs):
            for s in ("seed", "rank", "forbidden", "id_0"):
                self.assertNotIn(s, content)
            self.assertIn("测试条件", content)
            return validate({"items": [[1, 2, "理由", "正文"]]})

        with patch.object(grade2, "ask", side_effect=stub):
            result = score_group(
                "x",
                {"id": "T", "question": "提问", "criteria": "测试条件", "seed_chunk_id": "forbidden"},
                self.docs[:1],
            )
        self.assertEqual(result[0]["chunk_id"], "id_0")

    def test_cross_judge_sample(self):
        q = {"id": "T", "seed_chunk_id": "0"}
        items = [{"chunk_id": str(i), "score": 0 if i < 8 else i - 7} for i in range(10)]
        keys = samples(q, items)
        self.assertEqual(5, len(set(keys)))
        self.assertTrue({"0", "8", "9"}.issubset(keys))
        self.assertEqual(set(keys), set(samples(q, items[::-1])))

    def test_counts_are_pairs_not_unique_documents(self):
        docs = {d.id: d for d in self.docs}
        pairs = {("a", "id_0"): {"score": 2}, ("a", "id_2"): {"score": 2}, ("b", "id_0"): {"score": 0}}
        summary = summarize(pairs, docs)
        self.assertEqual(
            (
                summary["en"],
                summary["en_grades"]["2"],
                summary["direct_topics"],
                summary["multiple_direct_topics"],
            ),
            (3, 2, 1, 1),
        )
