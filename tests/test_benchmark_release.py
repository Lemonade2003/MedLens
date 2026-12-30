"""Offline fixtures for provenance, blind inputs, quote checks and qrels integrity."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from medlens.benchmark import judging, release


class PilotTests(unittest.TestCase):
    def setUp(self):
        self.doc = SimpleNamespace(
            id="hidden-id",
            page_content="aB\n   cD 片段",
            metadata={
                "organization": "Example",
                "collection": "public",
                "language": "zh",
                "rank": 5,
                "seed": True,
            },
        )
        self.positive = {"score": 2, "reason": "原文指明", "quote": "片段"}
        self.negative = {"score": 0, "reason": "不支持", "quote": ""}

    def grade(self, items, model="fixture", stage="labels"):
        def stub(model, rules, user, parse, **kwargs):
            fields = json.loads(user)
            self.assertEqual(fields["问题"], "问题？")
            self.assertNotIn("hidden-id", user)
            self.assertNotIn("rank", user)
            self.assertNotIn("seed", user)
            return parse({"items": items})

        with patch.object(judging, "ask", side_effect=stub):
            return judging.annotate_batch(model, "问题？", [self.doc], stage)

    def test_only_secondary_zero_may_omit_reason(self):
        blank = [[1, 0, "", ""]]
        with self.assertRaises(ValueError):
            self.grade(blank)
        with self.assertRaises(ValueError):
            self.grade([[1, 1, "", "片段"]], judging.GLM, "audit")
        (row,) = self.grade(blank, judging.GLM, "audit")
        self.assertEqual(row["score"], 0)
        self.assertEqual(row["reason"], "GLM 未附零分理由")

    def test_blind_and_exact_quote(self):
        (row,) = self.grade([[1, 2, "理由", "AB CD"]])
        self.assertFalse(row["quote_review"])
        self.assertEqual(row["quote"], "aB\n   cD")
        (row,) = self.grade([[1, 1, "理由", "不是原句"]])
        self.assertTrue(row["quote_review"])
        with self.assertRaises(ValueError):
            release.validate_grade(row, self.doc)

    def test_missing_duplicate_out_of_range_and_bool(self):
        sample = [1, 0, "理由", ""]
        for values in (
            [],
            [sample, sample],
            [[2, 0, "理由", ""]],
            [[1, True, "理由", ""]],
            [[1, 3, "理由", ""]],
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.grade(values)

    def test_duplicate_and_unverified(self):
        p = {"query_id": "P", "chunk_id": self.doc.id, **self.negative}
        with self.assertRaises(ValueError):
            release.indexed([p, p])
        with self.assertRaises(ValueError):
            release.validate_grade({**p, "quote": "片段"}, self.doc)
        with self.assertRaises(ValueError):
            release.validate_grade({**self.positive, "quote": "不存在"}, self.doc)

    def test_explicit_adjudication(self):
        p = {"query_id": "P", "chunk_id": self.doc.id}
        k = ("P", self.doc.id)
        votes = {k: {"review": self.positive, "qwen": self.negative}}
        docs = {self.doc.id: self.doc}
        with self.assertRaises(ValueError):
            release.adjudicate(votes, {k}, [], docs)
        out = release.adjudicate(votes, {k}, [{**p, "use": "review", "note": "核对原句"}], docs)
        self.assertEqual(out[0]["score"], 2)
        self.assertEqual(out[0]["votes"], {"review": 2, "qwen": 0})
        self.assertTrue(release.as_tsv(out).endswith("P\thidden-id\t2\n"))
        self.assertIn("P\thidden-id\t0\n", release.as_tsv([{**p, "score": 0}]))

    def test_batches_are_disjoint(self):
        for size in (1, 14, 15, 32, 100):
            data = list(range(size))
            batches = list(judging._batches(data))
            self.assertEqual(sorted(i for b in batches for i in b), data)
            self.assertLessEqual(max(map(len, batches)), 14)
