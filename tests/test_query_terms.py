"""Query expansion against the local MedLens terminology snapshot."""

import csv
import unittest
from pathlib import Path

from medlens.retrieval.terms import _key, resolve_term
from medlens.retrieval.tokenizer import SYNONYMS, _records


@unittest.skipUnless(
    (Path(__file__).resolve().parents[1] / "data/terminology/synonyms/aliases.jsonl").is_file(),
    "Requires full local snapshot: data/terminology/synonyms/aliases.jsonl",
)
class QueryTermTests(unittest.TestCase):
    def test_query_forms(self):
        for text, canonical, expected in [
            (" ＣｅＡ ", "癌胚抗原", "Carcinoembryonic antigen"),
            ("HbA1c", "糖化血红蛋白", "glycated hemoglobin"),
            ("糖化血红蛋白", "糖化血红蛋白", "HbA1c"),
            ("ALT", "丙氨酸氨基转移酶", "谷丙转氨酶"),
            ("谷丙转氨酶", "丙氨酸氨基转移酶", "ALT"),
            ("TSH", "促甲状腺激素", "促甲状腺素"),
            ("Thyroid‑stimulating hormone", "促甲状腺激素", "TSH"),
            ("ＬＤＬ－Ｃ", "低密度脂蛋白胆固醇", "LDL Cholesterol"),
        ]:
            with self.subTest(text=text):
                match = resolve_term(text)
                self.assertEqual(match.original, text)
                self.assertEqual(match.status, "expanded")
                self.assertEqual(match.canonical_zh, canonical)
                self.assertIn(expected, match.expansions)

    def test_no_reverse_lookup_or_substring_matching(self):
        for status, terms in {
            "ambiguous": ["PCT", "Ｔｇ", "白蛋白", "白蛋白（BCG法）"],
            "blocked": ["ACTH", "UIBC", "TRBC1阳性率", "血清白蛋白", "★癌胚抗原(化学发光 法)"],
            "unknown": ["", "ALT-", "xCEA", "我的TSH偏高"],
        }.items():
            for text in terms:
                with self.subTest(text=text):
                    match = resolve_term(text)
                    self.assertEqual(match.original, text)
                    self.assertEqual(match.status, status)
                    self.assertIsNone(match.concept_id)
                    self.assertEqual(match.expansions, [])

    def test_no_safe_addition(self):
        match = resolve_term("尿微量白蛋白")
        self.assertEqual(match.status, "matched")
        self.assertEqual(match.canonical_zh, match.original)
        self.assertIsNone(match.canonical_en)  # LOINC reference label only.
        self.assertEqual(match.expansions, [])
        self.assertNotIn("白蛋白", resolve_term("ALB").expansions)

    def test_distinct_measurements(self):
        direct = resolve_term("直接胆红素")
        indirect = resolve_term("间接胆红素")
        self.assertIn("DBIL", direct.expansions)
        self.assertIn("IBIL", indirect.expansions)
        self.assertTrue(set(direct.expansions).isdisjoint(indirect.expansions))
        self.assertNotEqual(resolve_term("NEUT%").concept_id, resolve_term("NEUT#").concept_id)

    def test_expansion_policy_for_every_query_alias(self):
        with (SYNONYMS / "ambiguous_terms.csv").open(encoding="utf-8-sig", newline="") as stream:
            ambiguous = {row["term_key"] for row in csv.DictReader(stream)}
        permitted = {
            (row["concept_id"], row["alias"])
            for row in _records(SYNONYMS / "aliases.jsonl")
            if row["can_expand"] is True
            and row["relation"] == "query"
            and row["direction"] == "expand_only"
            and row["term_key"] not in ambiguous
        }
        for cid, alias in permitted:
            match = resolve_term(alias)
            self.assertEqual(match.concept_id, cid, alias)
            self.assertLessEqual(len(match.expansions), 4)
            keys = [_key(term) for term in [alias, *match.expansions]]
            self.assertEqual(len(keys), len(set(keys)), alias)
            for term in match.expansions + match.abbreviations:
                self.assertIn((cid, term), permitted, alias)
