"""No live API is used. Check the LCEL chain, strict fallbacks and actual query text."""

import json
import unittest
from unittest.mock import Mock, patch

import httpx
from openai import RateLimitError
from pydantic import ValidationError

from medlens import llm
from medlens.retrieval.parse import Constraints, Entity, Extraction
from medlens.retrieval.query import build_query, compose
from medlens.retrieval.scope import ScopeError


def example(name="CEA", intent="purpose", direction=None):
    return Extraction(
        entities=[Entity(name=name, direction=direction)] if name else [],
        intents=[intent],
        qualifiers=[],
        filters=Constraints(),
    )


class QueryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests.portable_assets import local_queries

        local_queries(cls)

    def test_client_to_query_with_mocked_transport(self):
        requests = []

        def reply(request):
            requests.append(request)
            payload = json.loads(request.content)
            self.assertEqual(str(request.url), "https://example.test/v1" + "/chat/completions")
            self.assertEqual(payload["model"], llm.MODEL)
            self.assertNotIn("thinking", payload)
            self.assertEqual(payload["response_format"], {"type": "json_object"})
            self.assertEqual(payload["messages"][-1]["content"], question)
            obj = example()
            obj.filters.collection = "MedlinePlus"
            return httpx.Response(
                200,
                json={
                    "id": "sample",
                    "created": 0,
                    "object": "chat.completion",
                    "model": llm.MODEL,
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": obj.model_dump_json()},
                        }
                    ],
                },
            )

        question = "根据 MedlinePlus，CEA 检测有什么用途？"
        with (
            patch.object(llm, "MODEL", "test-model"),
            patch.object(llm, "credentials", return_value=("https://example.test/v1", "test-only")),
            patch.object(httpx.HTTPTransport, "handle_request", side_effect=reply),
        ):
            query = build_query(question)
        self.assertEqual(len(requests), 1)
        self.assertEqual(query.mode, "structured")
        self.assertEqual(query.filters, {"collection": "medlineplus"})
        self.assertEqual(query.original_query, question)
        self.assertEqual(query.sparse_query, "CEA 癌胚抗原 检测 用途")
        self.assertEqual(query.dense_query, "CEA（癌胚抗原）检测有什么用途？")

    def test_expansion_can_be_disabled(self):
        result = compose("CEA 检测有什么用途？", example(), expand=False)
        self.assertNotIn("癌胚抗原", result.sparse_query)
        self.assertNotIn("癌胚抗原", result.dense_query)

    def test_original_albumin_fixture(self):
        result = compose("测白蛋白需要哪种标本？", example("白蛋白", "specimen"))
        self.assertEqual(result.sparse_query, "白蛋白 标本")
        self.assertEqual(result.entities[0].status, "ambiguous")
        self.assertEqual(result.dense_query, "白蛋白检测需要采集什么类型的标本？")

    def test_source_is_not_a_second_query_term(self):
        question = "青岛市第八人民医院测白蛋白需要哪种标本？"
        parsed = example("白蛋白", "specimen")
        parsed.qualifiers = ["青岛市第八人民医院"]
        parsed.filters.organization = "青岛市第八人民医院"
        result = compose(question, parsed)
        self.assertEqual(result.filters, {"source_id": "cn-qd8"})
        self.assertEqual(result.sparse_query, "白蛋白 标本")
        self.assertEqual(result.dense_query, "白蛋白检测需要采集什么类型的标本？")

    def test_two_directions_and_qualifiers(self):
        parsed = example("白蛋白", "abnormal_meaning", "low")
        parsed.entities.append(Entity(name="球蛋白", direction="high"))
        q = "白蛋白偏低、球蛋白偏高分别意味着什么？"
        result = compose(q, parsed)
        self.assertEqual([e.direction for e in result.entities], ["low", "high"])
        self.assertEqual(result.dense_query, q)
        self.assertIn("降低", result.sparse_query)
        self.assertIn("升高", result.sparse_query)
        test = example("血糖", "reference_range")
        test.qualifiers = ["空腹"]
        q = "空腹血糖的参考范围是多少？"
        self.assertEqual(compose(q, test).dense_query, q)
        self.assertIn("空腹", compose(q, test).sparse_query)

    def test_swapped_directions_and_lost_modifiers(self):
        parsed = example("白蛋白", "abnormal_meaning", "high")
        parsed.entities.append(Entity(name="球蛋白", direction="low"))
        result = compose("白蛋白偏低，球蛋白偏高", parsed)
        self.assertEqual(result.fallback_reason, "direction_mismatch")
        result = compose("间接胆红素是什么？", example("胆红素", "definition"))
        self.assertEqual(result.fallback_reason, "partial_entity")
        self.assertEqual(result.dense_query, result.original_query)

    def test_negation_and_multiple_intents(self):
        for q in ("白蛋白没有偏低是什么意思？", "白蛋白的作用和检测用途是什么？"):
            parsed = example("白蛋白", "physiology")
            parsed.intents.append("purpose")
            self.assertEqual(compose(q, parsed).dense_query, q)
        q = "白蛋白没有偏低是什么意思？"
        self.assertEqual(compose(q, example("白蛋白", "abnormal_meaning")).sparse_query, q)

    def test_topic_without_entity(self):
        parsed = example(None, "discovery")
        parsed.qualifiers = ["kidney function"]
        question = "Which tests measure kidney function?"
        plan = compose(question, parsed)
        self.assertEqual(plan.sparse_query, "kidney function tests")
        self.assertEqual(plan.dense_query, question)
        self.assertFalse(plan.filters)

    def test_guard_against_invented_input(self):
        for q, parsed in (
            ("PCT 是什么？", example("降钙素原")),
            ("What is healthy?", example("ALT")),
            ("白蛋白偏高", example("白蛋白", "abnormal_meaning", "low")),
            ("白蛋白偏低", example("白蛋白", "abnormal_cause")),
            ("高密度脂蛋白", example("高密度脂蛋白", "abnormal_meaning", "high")),
            ("测什么？", example(None, "other")),
        ):
            with self.subTest(q=q):
                plan = compose(q, parsed)
                self.assertEqual(plan.mode, "fallback")
                self.assertEqual(plan.dense_query, q)
                self.assertEqual(plan.sparse_query, q)

    def test_failed_call_keeps_scope_and_does_not_retry(self):
        chain = Mock()
        chain.invoke.side_effect = TimeoutError("sensitive failure detail")
        q = "只查英文资料，ALT 是什么？"
        plan = build_query(q, chain=chain)
        self.assertEqual(plan.filters, {"language": "en"})
        self.assertEqual(plan.mode, "fallback")
        self.assertNotIn("sensitive", plan.model_dump_json())
        chain.invoke.assert_called_once()
        for q in ("", "x" * 1001, "只查未收录医院的资料"):
            with self.assertRaises(ValueError):
                build_query(q, chain=chain)
        chain.invoke.assert_called_once()

    def test_rate_limit_falls_back_without_losing_hospital(self):
        request = httpx.Request("POST", "https://example.test/v1" + "/chat/completions")
        response = httpx.Response(429, request=request)
        chain = Mock()
        chain.invoke.side_effect = RateLimitError("limited", response=response, body=None)
        question = "青岛市第八人民医院测白蛋白需要哪种标本？"
        plan = build_query(question, chain=chain)
        self.assertEqual(plan.fallback_reason, "http_429")
        self.assertEqual(plan.filters, {"source_id": "cn-qd8"})
        self.assertEqual(plan.sparse_query, question)
        chain.invoke.assert_called_once()

    def test_no_unsupported_constraints(self):
        with self.assertRaises(ScopeError):
            compose("只查 MedlinePlus 的中文资料，CEA 是什么？", example())
        with self.assertRaises(ValidationError):
            Extraction.model_validate({**example().model_dump(), "filters": {"year": "2020"}})
        with self.assertRaises(ValidationError):
            Extraction.model_validate({**example().model_dump(), "intents": ["diagnosis"]})

    def test_bad_json_and_truncation(self):
        chain = Mock()
        for reason, content in (("length", example().model_dump_json()), ("stop", '{"test":')):
            raw = Mock(response_metadata={"finish_reason": reason}, content=content)
            chain.invoke.return_value = {"raw": raw, "parsed": example(), "parsing_error": None}
            plan = build_query("根据 MedlinePlus 查 CEA", chain=chain)
            self.assertEqual(plan.fallback_reason, "invalid_structured_output")
            self.assertEqual(plan.filters, {"collection": "medlineplus"})
