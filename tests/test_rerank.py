"""Reranking contract with in-memory RRF hits and an offline scorer."""

import unittest
from copy import deepcopy
from unittest.mock import Mock

from langchain_core.documents import Document

from medlens.retrieval.rerank import rerank


def chunk(key, rank):
    return Document(
        id=key,
        page_content=f"Lab tests\n\nPassage {key}",
        metadata={
            "title": "Lab tests",
            "context_header": "Lab tests",
            "source_id": "lab",
            "bm25": {"rank": rank, "terms": {"marker": 0.1}},
            "faiss": {"rank": rank, "score": 0.5},
            "rrf": {"rank": rank, "score": 2 / (60 + rank)},
        },
    )


class RerankTests(unittest.TestCase):
    def test_score_all_original_passages_then_take_stable_top_k(self):
        question = "上次提到的 marker，复查前要空腹吗？"
        docs = [chunk(key, rank) for rank, key in enumerate("xzab", 1)]
        before = deepcopy(docs)
        scorer = Mock()
        scorer.score.return_value = [-8.0, -1.5, -1.5, 3.25]

        hits = rerank(question, docs, k=3, scorer=scorer)

        scorer.score.assert_called_once_with(question, [d.page_content for d in before])
        self.assertEqual([d.id for d in hits], ["b", "z", "a"])
        expected = [(3, 3.25), (1, -1.5), (2, -1.5)]
        for rank, (hit, (index, score)) in enumerate(zip(hits, expected, strict=True), 1):
            self.assertIsNot(hit, docs[index])
            self.assertEqual(hit.page_content, before[index].page_content)
            info = {"rank": rank, "score": score}
            self.assertEqual(hit.metadata, {**before[index].metadata, "rerank": info})
        hits[0].metadata["bm25"]["terms"].clear()
        self.assertEqual(docs, before)

    def test_default_top_five(self):
        scorer = Mock()
        scorer.score.return_value = [float(i) for i in range(6)]
        docs = [chunk(str(i), i + 1) for i in range(6)]
        hits = rerank("marker", docs, scorer=scorer)
        self.assertEqual([d.id for d in hits], ["5", "4", "3", "2", "1"])

    def test_empty_candidates_skip_scoring(self):
        scorer = Mock()
        self.assertEqual(rerank("marker", [], scorer=scorer), [])
        scorer.score.assert_not_called()

    def test_invalid_scores(self):
        for scores in ([], [1.0, 2.0], [float("nan")], [float("inf")], [float("-inf")]):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                scorer = Mock()
                scorer.score.return_value = scores
                rerank("marker", [chunk("a", 1)], scorer=scorer)

    def test_invalid_question_or_k(self):
        scorer = Mock()
        scorer.score.return_value = [1.0]
        for question, k in (("", 1), ("  ", 1), ("marker", 0), ("marker", -1)):
            with self.subTest(question=question, k=k), self.assertRaises(ValueError):
                rerank(question, [chunk("a", 1)], k=k, scorer=scorer)
