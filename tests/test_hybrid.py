"""End-to-end rank plumbing without API calls or model downloads."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from langchain_core.documents import Document

from medlens.retrieval.hybrid import MedicalHybridRetriever
from medlens.retrieval.query import build_query
from medlens.retrieval.query_cli import _options, run
from medlens.retrieval.rerank import PAIR_LIMIT, BGEReranker


class ModelInputTests(unittest.TestCase):
    def test_paired_encoding_padding_and_restoring_positions(self):
        scorer = BGEReranker()
        scorer.encoder = Mock()
        scorer.encoder.token_to_id.return_value = 1
        scorer.session = Mock()
        sizes = [7, 4, 9, 512, PAIR_LIMIT, 530]
        passages = [str(size) for size in sizes]
        scorer.encoder.encode_batch.return_value = [SimpleNamespace(ids=[5] * size) for size in sizes]

        def predict(outputs, feed):
            self.assertEqual(outputs, ["logits"])
            ids, mask = feed["input_ids"], feed["attention_mask"]
            self.assertEqual(ids.dtype, np.int64)
            self.assertEqual(mask.dtype, np.int64)
            self.assertLessEqual(ids.size, 2048)
            np.testing.assert_array_equal(ids, np.where(mask, 5, 1))
            return [mask.sum(axis=1, keepdims=True).astype(np.float32)]

        scorer.session.run.side_effect = predict
        self.assertEqual(scorer.score("原问题", passages), sizes)
        self.assertGreater(scorer.session.run.call_count, 1)
        scorer.encoder.encode_batch.assert_called_once_with([("原问题", t) for t in passages])

    def test_no_truncation_no_fake_score(self):
        scorer = BGEReranker()
        scorer.encoder = Mock()
        scorer.session = Mock()
        scorer.encoder.encode_batch.return_value = [SimpleNamespace(ids=[0] * (PAIR_LIMIT + 1))]
        with self.assertRaisesRegex(ValueError, "exceeds"):
            scorer.score("q", ["doc"])
        scorer.session.run.assert_not_called()
        scorer.encoder.token_to_id.return_value = 1
        scorer.session.run.return_value = [np.array([[1.0, 2.0]])]
        with self.assertRaises(ValueError):
            scorer._batch([[2, 3]])

    def test_missing_or_replaced_model_asset(self):
        with tempfile.TemporaryDirectory() as tmp:
            scorer = BGEReranker(Path(tmp))
            self.assertEqual(scorer.score("q", []), [])
            with self.assertRaisesRegex(ValueError, "MEDLENS_RERANK_DIR"):
                _ = scorer.encoder
            (Path(tmp) / "tokenizer.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Unexpected reranker file"):
                _ = scorer.encoder


def _hits(route, keys):
    return [
        Document(
            id=key,
            page_content="body " + key,
            metadata={
                "collection": "medlineplus",
                "source_id": "mp",
                "language": "en",
                "locator": "1",
                route: {"rank": rank, "score": 20 - rank},
            },
        )
        for rank, key in enumerate(keys, 1)
    ]


class HybridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests.portable_assets import local_queries

        local_queries(cls)

    def setUp(self):
        def fake(target):
            ctx = patch("medlens.retrieval.hybrid." + target)
            self.addCleanup(ctx.stop)
            return ctx.start()

        self.sparse = fake("load_index")
        self.dense = fake("load_store")
        self.scorer = fake("BGEReranker")
        self.routes = fake("retrieve")
        self.routes.return_value = {"bm25": _hits("bm25", "abc"), "faiss": _hits("faiss", "dbe")}

    def test_rrf_only_no_model_and_repeat_usage(self):
        retriever = MedicalHybridRetriever(stage="rrf", recall_k=3, k=2)
        with patch("medlens.retrieval.query.chat", side_effect=AssertionError("network")):
            for _ in range(2):
                docs = retriever.invoke("根据 MedlinePlus 查 CEA")
                self.assertEqual([d.id for d in docs], ["b", "a"])
        self.sparse.assert_called_once()
        self.dense.assert_called_once()
        self.scorer.assert_not_called()
        self.assertEqual(self.routes.call_args.kwargs["k"], 3)
        plan = self.routes.call_args.args[0]
        self.assertEqual(plan.filters, {"collection": "medlineplus"})
        self.assertEqual(plan.mode, "original")

    def test_cli_reuses_one_plan_and_only_reranks_fusion_finalists(self):
        args = _options().parse_args(["rerank", "--recall-k", "3", "--fusion-k", "3", "-k", "2", "Q"])
        plan = build_query("Q", offline=True).model_copy(
            update={"sparse_query": "terms", "dense_query": "meaning", "mode": "structured"}
        )
        self.scorer.return_value.score.return_value = [0.0, 1.0, 2.0]
        with patch("medlens.retrieval.query_cli.build_query", return_value=plan) as parser:
            result = run(args)
        parser.assert_called_once()
        self.assertIs(self.routes.call_args.args[0], plan)
        self.scorer.return_value.score.assert_called_once_with("Q", ["body b", "body a", "body d"])
        hits = result["results"]["rerank"]
        self.assertEqual([d["id"] for d in hits], ["d", "a"])
        self.assertEqual(hits[0]["stages"]["rrf"]["rank"], 3)
        self.assertEqual(hits[0]["rank"], 1)
        self.assertEqual(hits[0]["stages"]["faiss"]["rank"], 1)
        self.assertNotIn("bm25", hits[0]["stages"])

    def test_empty_candidates(self):
        self.routes.return_value = {"bm25": [], "faiss": []}
        self.assertEqual(MedicalHybridRetriever().invoke("TSH"), [])
        self.scorer.assert_not_called()

    def test_limits_fail_before_calling_model_or_loading_data(self):
        for options in (
            ["-k", "11", "--fusion-k", "10"],
            ["--recall-k", "4", "--fusion-k", "9"],
            ["--rrf-c", "-1"],
            ["-k", "0"],
        ):
            args = _options().parse_args(["rerank", *options, "Q"])
            with (
                patch("medlens.retrieval.query_cli.build_query") as parser,
                self.assertRaises(ValueError),
            ):
                run(args)
            parser.assert_not_called()
        self.dense.assert_not_called()
        self.sparse.assert_not_called()
