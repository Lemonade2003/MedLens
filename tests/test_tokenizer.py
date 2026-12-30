"""Lexical retrieval against the current local MedLens terminology snapshot."""

import unittest

from medlens.retrieval import MedicalTokenizer
from medlens.retrieval.tokenizer import SYNONYMS, _lexicon
from tests.portable_assets import lexical_fixture


class MedicalTokenizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = MedicalTokenizer(lexical_fixture(cls))

    def test_similar_markers(self):
        for term in ("直接胆红素", "间接胆红素", "总胆红素", "尿微量白蛋白", "低密度脂蛋白胆固醇"):
            with self.subTest(term=term):
                self.assertEqual(self.tokenizer(term + "偏高"), [term, "偏高"])

    def test_manual_headings(self):
        cases = {
            "白细胞计数（WBC）": ["白细胞计数", "wbc"],
            "β2-微球蛋白（β2-MG）": ["β2-微球蛋白", "β2-mg"],
            "超敏C 反应蛋白（hs-CRP）": ["超敏c反应蛋白", "hs-crp"],
            "网织红细胞百分比（RET%）": ["网织红细胞百分比", "ret%"],
            "25-羟基维生素D（25(OH)D）": ["25-羟基维生素d", "25(oh)d"],
            "糖类抗原19-9(CA 19-9)": ["糖类抗原19-9", "ca19-9"],
            "D-二聚体（D-Di）": ["d-二聚体", "d-di"],
            "HPV16型DNA": ["hpv16型dna"],
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(self.tokenizer(text), expected)

    def test_query_and_document_tokens(self):
        q = "我的 ＬＤＬ－Ｃ 偏高，但是高密度脂蛋白胆固醇正常，说明什么？"
        self.assertEqual(self.tokenizer(q), ["ldl-c", "偏高", "高密度脂蛋白胆固醇", "正常", "说明"])
        self.assertEqual(self.tokenizer("LDL‑C"), self.tokenizer.tokenize("ldl-c"))
        self.assertEqual(self.tokenizer("CA 19-9"), self.tokenizer("ＣＡ１９－９"))
        self.assertEqual(self.tokenizer("CA19-9"), ["ca19-9"])

    def test_negation_and_results(self):
        self.assertEqual(
            self.tokenizer("未升高、无异常、未检出"), ["未", "升高", "无", "异常", "未检出"]
        )
        self.assertEqual(self.tokenizer("阴性（-）、阳性（+）"), ["阴性", "(-)", "阳性", "(+)"])
        self.assertEqual(self.tokenizer("钾偏低，钙正常"), ["钾", "偏低", "钙", "正常"])

    def test_special_symbols(self):
        self.assertEqual(
            self.tokenizer("NEUT% NEUT# Na+ HCO3- A/G 1,25(OH)2D"),
            ["neut%", "neut#", "na+", "hco3-", "a/g", "1,25(oh)2d"],
        )

    def test_english_and_token_boundaries(self):
        self.assertEqual(
            self.tokenizer("What is an ALT blood test used for?"), ["alt", "blood", "test", "used"]
        )
        self.assertEqual(
            self.tokenizer("HBsAg-positive and/or not detected"),
            ["hbsag", "positive", "not", "detected"],
        )
        self.assertEqual(self.tokenizer("HbA1c（糖化血红蛋白）"), ["hba1c", "糖化血红蛋白"])
        self.assertNotIn("ldl-c", self.tokenizer("XLDL-C LDL-Csomething"))

    def test_units(self):
        self.assertEqual(
            self.tokenizer("3.89～6.11mmol/L、mg/L、mg/dL"), ["3.89", "6.11", "mmol/l", "mg/l", "mg/dl"]
        )
        self.assertEqual(self.tokenizer("µmol/L μmol/l umol / L"), ["μmol/l"] * 3)
        self.assertEqual(self.tokenizer("3.2×10⁹/L 8.5%"), ["3.2", "10^9/l", "8.5", "%"])

    def test_tf_without_synonym_expansion(self):
        self.assertEqual(self.tokenizer("PCT、TG、PCT"), ["pct", "tg", "pct"])
        self.assertEqual(self.tokenizer("血色素 血色素"), ["血色素", "血色素"])

    def test_empty(self):
        for text in ("", "  \n", "！？ / —", "我的、吗"):
            self.assertEqual(self.tokenizer(text), [])

    @unittest.skipUnless((SYNONYMS / "concepts.jsonl").is_file(), "Requires full term inventory")
    def test_lexicon_no_truncated_matches(self):
        han, protected = _lexicon(SYNONYMS)
        self.assertIn("糖化血红蛋白", han)
        self.assertNotIn("☆血清糖类抗原125", protected)
        for term in han | protected:
            self.assertEqual(self.tokenizer(term), [term], term)
