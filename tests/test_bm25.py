"""BM25 unit, LangChain integration and optional published snapshot checks."""

import math
import tempfile
import unittest
from pathlib import Path

from langchain_core.documents import Document

from medlens.loading.base import read_json
from medlens.retrieval.bm25 import OUTPUT, Index, _reload, fit, load_index
from medlens.retrieval.comparison import review_key, summarise, verify_weights
from medlens.retrieval.retriever import MedicalBM25Retriever
from medlens.retrieval.tokenizer import MedicalTokenizer
from tests.portable_assets import lexical_fixture


class SparseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenize = MedicalTokenizer(lexical_fixture(cls))
        cls.docs = [
            Document(id=str(i), page_content=text)
            for i, text in enumerate(
                ("间接胆红素 升高 升高", "直接胆红素 升高", "NEUT% PCT", "NEUT# PCT")
            )
        ]
        cls.tokens = [cls.tokenize(d.page_content) for d in cls.docs]
        cls.index = Index(fit(cls.tokens), cls.docs, cls.tokenize, list(map(len, cls.tokens)), {})
        cls.r = MedicalBM25Retriever(index=cls.index)

    def test_formula_and_postings(self):
        _, stats = verify_weights(self.index)
        self.assertEqual(stats["postings_checked"], 8)
        rows, weights = self.index.postings("升高")
        self.assertEqual(set(rows), {0, 1})
        d = dict(zip(rows, weights, strict=True))
        expected = math.log(2) * 2 / (2 + 1.2 * (0.25 + 0.75 * 3 / 2.25))
        self.assertAlmostEqual(d[0], expected, places=6)

    def test_filter_oov_and_no_padding(self):
        for text in ["", "？！", "xyz729462zz", "的"]:
            self.assertEqual(self.r.invoke(text), [])
        self.assertEqual([x.id for x in self.r.invoke("NEUT% XYZ729462zz")], ["2"])
        self.assertEqual([x.id for x in self.r.invoke("NEUT#")], ["3"])

    def test_stable_ties_and_limits(self):
        self.assertEqual([x.id for x in self.r.invoke("PCT")], ["2", "3"])
        self.assertEqual(len(MedicalBM25Retriever(index=self.index, k=1).invoke("PCT")), 1)
        with self.assertRaises(ValueError):
            MedicalBM25Retriever(index=self.index, k=0)

    def test_repeated_query_terms_and_metadata(self):
        first = self.r.invoke("升高")[0].metadata["bm25"]
        twice = self.r.invoke("升高 升高")[0].metadata["bm25"]
        self.assertAlmostEqual(twice["score"], 2 * first["score"])
        self.assertAlmostEqual(sum(twice["terms"].values()), twice["score"])
        self.assertNotIn("bm25", self.docs[0].metadata)
        a = self.r.invoke("间接胆红素 升高")[0]
        self.assertEqual(a.id, "0")
        self.assertEqual(set(a.metadata["bm25"]["terms"]), {"间接胆红素", "升高"})

    def test_bad_inputs(self):
        for x in ([], [[]], [["x"], []]):
            with self.assertRaises(ValueError):
                fit(x)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "manifest.json").write_text('{"input_sha256":"wrong"}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "snapshot changed"):
                _reload(path, self.docs, "correct", self.tokenize)

    def test_review_identity_and_missing_ratings(self):
        a, b = self.docs[:2]
        self.assertNotEqual(review_key("u", a), review_key("v", a))
        self.assertNotEqual(review_key("u", a), review_key("u", b))
        self.assertNotEqual(
            review_key("u", a), review_key("u", a.model_copy(update={"page_content": "new"}))
        )
        graded = [{"review": {"grade": i}} for i in (1, 0, 2)]
        s = summarise([{"bm25": graded, "faiss": [{"review": None}] * 3, "overlap": 1}])
        self.assertEqual(s["bm25"]["direct_at_1"], 0)
        self.assertEqual(s["bm25"]["any_direct_in_3"], 1)
        self.assertEqual(s["faiss"]["fully_reviewed_queries"], 0)


@unittest.skipUnless((OUTPUT / "manifest.json").exists(), "Build BM25 first")
class SnapshotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = load_index()

    def test_actual_scores(self):
        postings, _ = self.index.postings("间接胆红素")
        self.assertEqual(len(postings), 8)
        doc = self.index.docs[3027]
        self.assertEqual(doc.id, "cn-qd8:p60t1r8#c001")
        self.assertAlmostEqual(self.index.scores(["间接胆红素", "升高"])[3027], 7.026278, places=5)

    @unittest.skipUnless((OUTPUT / "comparison.json").exists(), "Run bm25-view first")
    def test_comparison_ranks(self):
        report = read_json(OUTPUT / "comparison.json")
        self.assertEqual(report["input_sha256"], self.index.manifest["input_sha256"])
        self.assertEqual(len(report["queries"]), 8)
        self.assertEqual(
            summarise(report["queries"]),
            {k: report["summary"][k] for k in ("bm25", "faiss", "mean_overlap_at_10")},
        )
        r = MedicalBM25Retriever(index=self.index)
        for q in report["queries"]:
            self.assertEqual([d.id for d in r.invoke(q["text"])], [h["id"] for h in q["bm25"]])
            for route in ("bm25", "faiss"):
                for hit in q[route]:
                    self.assertEqual(hit["id"], self.index.docs[hit["row"]].id)
                    if hit["rank"] > 3:
                        self.assertIsNone(hit["review"])
