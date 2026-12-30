"""Public demo checks. These run without the private corpus, local models or API access."""

import unittest

from medlens.loading.base import jsonl
from medlens.replay import EXAMPLES, rankings, replay


class ReplayTests(unittest.TestCase):
    def test_public_record(self):
        r = replay(topic="T21")
        self.assertAlmostEqual(r["retrieval"]["dense"]["recall"], 0.6917, places=4)
        self.assertAlmostEqual(r["retrieval"]["zh"]["recall"], 0.9389, places=4)
        self.assertAlmostEqual(r["retrieval"]["zh"]["mrr"], 0.95)
        self.assertEqual(r["retrieval"]["zh"]["found"], 62)
        self.assertEqual(r["compression"]["kept"], 99)
        self.assertEqual((r["dev_judge"]["tp"], r["dev_judge"]["fn"]), (49, 8))
        self.assertEqual(r["judgments_excluded"], 3)

    def test_no_label_leakage(self):
        q = next(iter(jsonl(EXAMPLES / "retrieval.jsonl")))
        self.assertEqual(rankings(q), rankings({**q, "grades": {}}))
        with self.assertRaisesRegex(ValueError, "RRF order"):
            rankings({**q, "candidates": list(reversed(q["candidates"]))})

    def test_candidate_membership(self):
        r = replay(k=10, topic="T02")

        def ids(name):
            return {v["chunk"] for v in r["trace"][name]}

        self.assertEqual(ids("rrf"), ids("zh"))
        self.assertEqual(ids("rrf"), ids("en"))
        self.assertEqual(r["compression"]["questions"], 50)
