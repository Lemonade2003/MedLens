"""Deterministic reranking tests using synthetic scores only."""

import unittest
from copy import deepcopy

from medlens.retrieval.bilingual_rerank import dual_score, orders


class BilingualRerankTests(unittest.TestCase):
    def test_language_slots_and_full_ranks_are_distinct(self):
        # Large cross-language logits must not compete for the matched queues.
        ids = ["z1", "e1", "e2", "z2"]
        langs = ["zh", "en", "en", "zh"]
        zh = [-2.0, 100.0, 5.0, 0.0]
        en = [5.0, -1.0, 3.0, 100.0]
        before = deepcopy((ids, langs, zh, en))
        ranked = orders(ids, langs, zh, en)
        self.assertEqual(ranked["zh"], ["e1", "e2", "z2", "z1"])
        self.assertEqual(ranked["en"], ["z2", "z1", "e2", "e1"])
        self.assertEqual(ranked["matched"], ["z2", "e2", "e1", "z1"])
        self.assertEqual(ranked["dual"], ["z2", "e1", "e2", "z1"])
        for values in ranked.values():
            self.assertCountEqual(values, ids)
        self.assertEqual((ids, langs, zh, en), before)

    def test_ties_keep_first_stage_order_even_when_queries_disagree(self):
        ids = ["z", "a", "b"]
        langs = ["zh", "en", "zh"]
        same = orders(ids, langs, [1, 1, 1], [0, 0, 0])
        self.assertEqual(same, dict.fromkeys(("zh", "en", "matched", "dual"), ids))
        # z and a have swapped ranks (3,1) and (1,3). Neither ID nor the
        # Chinese ranking is permitted to break this tie in favor of a.
        ranked = orders(ids, langs, [1, 3, 2], [3, 1, 2])
        self.assertEqual(ranked["dual"], ["z", "a", "b"])
        self.assertEqual(ranked["matched"], ["b", "a", "z"])
        self.assertGreater(dual_score(1, 3), dual_score(2, 2))

    def test_empty_single_and_single_language(self):
        self.assertEqual(orders([], [], [], []), {"zh": [], "en": [], "dual": [], "matched": []})
        for lang in ("zh", "en"):
            with self.subTest(lang=lang):
                one = orders(["abc"], [lang], [0], [-1])
                self.assertTrue(all(r == ["abc"] for r in one.values()))
                mixed = orders(["c", "a", "b"], [lang] * 3, [-1, -1, 3], [0, 1, 0])
                self.assertEqual(mixed["matched"], mixed[lang])
                self.assertEqual(mixed["zh"], ["b", "c", "a"])
                self.assertEqual(mixed["en"], ["a", "c", "b"])

    def test_one_based_rrf_and_invalid_ranks(self):
        self.assertEqual(dual_score(1, 10), 1 / 61 + 1 / 70)
        self.assertEqual(dual_score(1, 10), dual_score(10, 1))
        for bad in (0, -1, True, 3.0, "1", None):
            for pair in ((bad, 1), (1, bad)):
                with self.subTest(pair=pair), self.assertRaises(ValueError):
                    dual_score(*pair)

    def test_invalid_candidates_and_logits(self):
        data = [["a", "b"], ["zh", "en"], [1.0, 2.0], [3.0, 4.0]]
        for field in range(4):
            bad = deepcopy(data)
            bad[field].pop()
            with self.subTest(field=field), self.assertRaises(ValueError):
                orders(*bad)
        invalid = [float("nan"), float("inf"), -float("inf"), True, "0.5", None]
        for field, variants in enumerate((["a", " ", 42], ["EN", "", None], invalid, invalid)):
            for value in variants:
                bad = deepcopy(data)
                bad[field][-1] = value
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    orders(*bad)
