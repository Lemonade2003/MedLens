"""Offline QA tests. Real request assembly, source binding and response validation."""

import json
import unittest
from unittest.mock import call, patch

from langchain_core.documents import Document

from medlens.qa import generation, pipeline
from medlens.qa.context import build_context

QUESTION = "甲组的示例编号是什么？"
BODY = "练习表格\n甲组编号为 12。"
USAGE = {"prompt_tokens": 100, "completion_tokens": 20}


def hit(rank, text):
    return Document(
        id=f"chunk-{rank}",
        page_content=text,
        metadata={
            "collection": "china_pdf",
            "organization": "示例机构",
            "title": "练习表格",
            "locator": f"第 {rank} 页",
            "path": "china_pdf/raw/private.pdf",
            "source_url": "https://example.org/manual.pdf",
            "rrf": {"rank": rank, "ranks": {"zh_dense": rank}},
            "rerank": {"rank": rank, "score": 1 / rank},
            "grade": 2,
            "criteria": "private-rubric",
        },
    )


def answer(ref="S1", quote="甲组编号为 12。", text="甲组的编号是 12。"):
    return {
        "status": "answered",
        "claims": [{"text": text, "citations": [{"ref": ref, "quote": quote}]}],
        "gap": "",
    }


class GenerationTests(unittest.TestCase):
    def setUp(self):
        self.context = build_context(QUESTION, [hit(1, BODY)])
        self.model = self.enterContext(patch.object(generation, "json_call"))

    def test_no_sources_skips_generation(self):
        result = generation.respond({"question": QUESTION}, [])
        self.model.assert_not_called()
        self.assertEqual(result["status"], "insufficient")
        self.assertTrue(result["gap"])
        self.assertEqual(result["claims"], [])
        self.assertEqual(result["attempts"], 0)
        self.assertEqual(result["usage"], {})

    def test_reference_is_scoped_to_this_question_and_retry_reuses_only_current_packet(self):
        previous = build_context("上一题？", [hit(1, "上一题的资料。"), hit(2, BODY)])
        stale = answer(ref="S2")
        self.model.side_effect = [(stale, USAGE), (stale, USAGE), (answer(), USAGE)]
        self.assertEqual(generation.generate(previous)["attempts"], 1)
        result = generation.generate(self.context)
        self.assertEqual(result["attempts"], 2)
        self.assertEqual(result["claims"], answer()["claims"])
        self.assertEqual(
            self.model.call_args_list[1:], [call(generation.SYSTEM, self.context["prompt"])] * 2
        )

    def test_two_invalid_quotes_fail_closed(self):
        self.model.side_effect = [
            (answer(quote="甲组编号为 13。"), USAGE),
            (answer(quote="虚构的原文"), USAGE),
        ]
        with self.assertRaises(RuntimeError) as failure:
            generation.generate(self.context)
        self.assertEqual(self.model.call_count, 2)
        self.assertNotIn("虚构的原文", str(failure.exception))

    def test_gap_disguised_as_cited_claim_is_rejected(self):
        for text in ("资料未说明这个关系。", "材料中没有直接提及。", "现有证据不足。"):
            with self.subTest(text=text):
                self.model.reset_mock()
                self.model.return_value = (answer(text=text), USAGE)
                with self.assertRaises(RuntimeError):
                    generation.generate(self.context)
                self.assertEqual(self.model.call_count, 2)

    def test_ask_binds_original_question_and_only_allowed_fields(self):
        request = {
            "english": "What is the example number for group A?",
            "plan": {
                "original_query": QUESTION,
                "entities": [],
                "intents": [],
                "qualifiers": [],
                "filters": {},
                "sparse_query": "甲组 编号",
                "dense_query": "请查看练习表格",
                "mode": "structured",
            },
        }
        self.model.return_value = (answer(ref="S2"), USAGE)
        # Keep the real Retriever and replace only the heavy search backend and model calls.
        engine = pipeline.Retriever()
        engine.bm25, engine.store, engine.scorer = object(), object(), object()
        hits = [hit(1, "乙组编号为 25。"), hit(2, BODY)]
        with (
            patch.object(generation, "plan_question", return_value=request) as plan,
            patch.object(pipeline, "search", return_value=hits) as search,
        ):
            result = generation.ask(QUESTION, engine=engine)
        plan.assert_called_once_with(QUESTION)
        search.assert_called_once()
        self.model.assert_called_once_with(generation.SYSTEM, result["prompt"])
        self.assertEqual(
            json.loads(result["prompt"]),
            {
                "question": QUESTION,
                "evidence": [
                    {
                        "ref": f"S{i}",
                        "source": "示例机构",
                        "title": "练习表格",
                        "locator": f"第 {i} 页",
                        "collection": "国内手册与标准",
                        "text": doc.page_content,
                    }
                    for i, doc in enumerate(hits, 1)
                ],
            },
        )
        self.assertEqual(result["claims"], answer(ref="S2")["claims"])
        self.assertEqual(result["sources"][1]["id"], hits[1].id)
        self.assertEqual(result["sources"][1]["url"], hits[1].metadata["source_url"])
        self.assertEqual(result["usage"], USAGE)
