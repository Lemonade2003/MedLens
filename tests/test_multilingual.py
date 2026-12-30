"""Bilingual ablations without live translation, model inference or data snapshots."""

import unittest
from copy import deepcopy
from unittest.mock import Mock, patch

from langchain_core.documents import Document

from medlens.retrieval.fusion import fuse
from medlens.retrieval.multilingual import fuse_multi, prepare, recall, search
from medlens.retrieval.query import MedicalQuery


def plan():
    return MedicalQuery(
        original_query="体检中 ALT 和血钾分别是什么？",
        sparse_query="体检 alt 血钾",
        dense_query="health 体检 血钾",
        filters={"organization": "lab"},
        entities=[],
        intents=["definition"],
        qualifiers=[],
        mode="structured",
    )


TRANSLATION = {
    "english": "What are ALT and serum potassium in a health check?",
    "terms": [
        {"zh": "ALT", "en": "ALT"},
        {"zh": "血钾", "en": "serum potassium"},
        {"zh": "血钾", "en": "Serum Potassium"},
    ],
}


def doc(key, **metadata):
    return Document(id=key, page_content=f"body {key}", metadata=metadata)


class MultilingualTests(unittest.TestCase):
    def test_factorial_queries_preserve_input_and_do_not_repeat_terms(self):
        source = plan()
        base = {"zh_bm25": source.sparse_query, "zh_dense": source.dense_query}
        expanded = {
            "zh_bm25": "体检 alt 血钾 serum potassium",
            "zh_dense": "health 体检 血钾 ALT serum potassium",
        }
        english = dict.fromkeys(("en_bm25", "en_dense"), TRANSLATION["english"])
        self.assertEqual(prepare(source, {}, "base"), base)
        self.assertEqual(prepare(source, TRANSLATION, "A"), expanded)
        self.assertEqual(prepare(source, TRANSLATION, "B"), base | english)
        self.assertEqual(prepare(source, TRANSLATION, "C"), expanded | english)
        self.assertEqual(source, plan())
        self.assertEqual(prepare(source, {"terms": []}, "A"), base)

    def test_reject_wrong_arms_empty_questions_and_unquoted_terms(self):
        cases = [
            ("D", {}),
            ("B", {"english": " "}),
            ("A", {"terms": [{"zh": "not present", "en": "unrelated"}]}),
            ("A", {"terms": [{"zh": "血钾", "en": ""}]}),
        ]
        for arm, translation in cases:
            with self.subTest(arm=arm), self.assertRaises(ValueError):
                prepare(plan(), translation, arm)

    @patch("medlens.retrieval.multilingual.retrieve")
    def test_cache_reuses_query_pairs_never_filters_or_depth(self, retrieve):
        retrieve.return_value = {"bm25": [doc("a", bm25={"score": 1})], "faiss": []}
        source = plan()
        opts = {"bm25": object(), "store": object(), "cache": {}}
        first = recall(source, TRANSLATION, "base", **opts)
        first["zh_bm25"][0].metadata["bm25"].clear()
        for arm in ("A", "B", "C"):
            results = recall(source, TRANSLATION, arm, **opts)
            self.assertEqual(set(results), set(prepare(source, TRANSLATION, arm)))
            self.assertEqual(results["zh_bm25"][0].metadata["bm25"]["score"], 1)
        self.assertEqual(retrieve.call_count, 3)
        for call in retrieve.call_args_list:
            self.assertEqual(call.args[0].filters, {"organization": "lab"})
        en = retrieve.call_args_list[2].args[0]
        self.assertEqual(en.sparse_query, TRANSLATION["english"])
        self.assertEqual(en.dense_query, TRANSLATION["english"])
        recall(source, TRANSLATION, "C", **opts, k=5)
        self.assertEqual(retrieve.call_count, 5)
        source.filters = {"organization": "other"}
        recall(source, TRANSLATION, "C", **opts)
        self.assertEqual(retrieve.call_count, 7)
        self.assertEqual(retrieve.call_args.args[0].filters, source.filters)

    def test_base_matches_product_fusion_including_details(self):
        lex = [doc("z", bm25={"score": 1}), doc("a")]
        vec = [doc("b"), doc("z", faiss={"score": 0.1})]
        self.assertEqual(
            fuse_multi({"zh_dense": vec, "zh_bm25": lex}),
            fuse({"bm25": lex, "faiss": vec}),
        )

    def test_four_route_evidence_and_duplicates(self):
        routes = {
            "zh_dense": [doc("a"), doc("a"), doc("x")],
            "zh_bm25": [doc("b"), doc("x")],
            "en_dense": [doc("c"), doc("x")],
            "en_bm25": [doc("d"), doc("x")],
        }
        before = deepcopy(routes)
        results = fuse_multi(routes)
        self.assertEqual([d.id for d in results], ["x", "a", "b", "c", "d"])
        self.assertEqual(fuse_multi(dict(reversed(routes.items())), k=1), results[:1])
        info = results[0].metadata["rrf"]
        self.assertAlmostEqual(info["score"], 3 / 62 + 1 / 63)
        self.assertEqual(info["ranks"]["zh_dense"], 3)
        self.assertEqual(results[1].metadata["rrf"]["score"], 1 / 61)
        self.assertEqual(routes, before)

    def test_tied_scores_prefer_best_individual_rank_then_id(self):
        routes = {
            "left": [doc(c) for c in "cza"],
            "right": [doc(c) for c in "bydefa"],
            "third": [],
        }
        self.assertEqual([d.id for d in fuse_multi(routes, c=0)], list("bcyzadef"))

    def test_short_invalid_or_conflicting_lists(self):
        self.assertEqual(fuse_multi({}), [])
        for kwargs in ({"k": False}, {"k": 0}, {"c": -1}, {"c": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                fuse_multi({}, **kwargs)
        with self.assertRaisesRegex(ValueError, "Document.id"):
            fuse_multi({"one": [doc(" ")]})
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            fuse_multi({"a": [doc("x")], "b": [Document(id="x", page_content="other")]})

    @patch("medlens.retrieval.multilingual.retrieve")
    def test_search_uses_original_question_and_only_fused_finalists(self, retrieve):
        retrieve.side_effect = [
            {"bm25": [doc("z")], "faiss": [doc("a")]},
            {"bm25": [doc("z")], "faiss": [doc("b")]},
        ]
        scorer = Mock()
        scorer.score.return_value = [0.1, 0.9]
        hits = search(plan(), TRANSLATION, "C", bm25=True, store=True, scorer=scorer, fusion_k=2, k=1)
        scorer.score.assert_called_once_with(plan().original_query, ["body z", "body a"])
        self.assertEqual([d.id for d in hits], ["a"])
        self.assertEqual(hits[0].metadata["rrf"]["rank"], 2)
        self.assertEqual(hits[0].metadata["rerank"]["rank"], 1)
        with self.assertRaises(ValueError):
            search(plan(), TRANSLATION, "A", fusion_k=2, k=3)
