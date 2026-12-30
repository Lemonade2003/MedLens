"""Offline tests for complete-chunk assembly and evidence-bound citations."""

import json
import unittest
from copy import deepcopy

from langchain_core.documents import Document

from medlens.qa.context import build_context, validate_answer

QUESTION = "示例表格中编号的区间是什么？"
BODY = "模拟项目甲\n表格中的示例区间为 12–34 U/L，适用于甲组。"
OTHER = "Example B\nThe second row applies to group B only."


def hit(rank, text, chunk=None):
    return Document(
        id=chunk or f"manual:p{rank}#c001",
        page_content=text,
        metadata={
            "collection": "china_pdf",
            "organization": "示例机构",
            "title": "练习资料",
            "source_id": "manual",
            "locator": f"第 {rank} 页",
            "path": "china_pdf/sample.pdf",
            "source_url": "https://example.org/manual.pdf",
            "language": "zh" if rank == 1 else "en",
            "rrf": {"rank": rank, "ranks": {"zh_dense": rank}},
            "rerank": {"rank": rank, "score": 1.0 / rank},
            "grade": 2,
            "criteria": "hidden-rubric",
            "metadata_field": "not-for-prompt",
        },
    )


class ContextTests(unittest.TestCase):
    def test_full_chunks_in_rank_order_and_prompt_allowlist(self):
        docs = [hit(1, BODY), hit(2, OTHER), hit(3, "outside-top-k")]
        result = build_context(QUESTION, docs, top_k=2)
        prompt = result["prompt"]
        packet = json.loads(prompt)
        self.assertEqual(result["context_chars"], len(prompt))
        self.assertEqual(packet["question"], QUESTION)
        self.assertEqual(len(packet["evidence"]), 2)
        for rank, (doc, source, evidence) in enumerate(
            zip(docs[:2], result["sources"], packet["evidence"], strict=True), 1
        ):
            self.assertEqual(
                (source["ref"], source["id"], source["text"]), (f"S{rank}", doc.id, doc.page_content)
            )
            self.assertEqual(evidence["ref"], source["ref"])
            self.assertEqual(evidence["text"], doc.page_content)
        self.assertEqual([r["id"] for r in result["ranking"]], [d.id for d in docs])
        self.assertFalse(result["ranking"][2]["ref"])
        for forbidden in ("outside-top-k", "hidden-rubric", "not-for-prompt", '"grade"'):
            self.assertNotIn(forbidden, prompt)

    def test_budget_boundary_is_inclusive_and_never_skips_a_large_chunk(self):
        docs = [hit(1, BODY), hit(2, OTHER * 50), hit(3, "tiny")]
        char_count = build_context(QUESTION, docs[:2])["context_chars"]
        exact = build_context(QUESTION, docs, max_chars=char_count)
        self.assertEqual([d["text"] for d in exact["sources"]], [BODY, OTHER * 50])
        smaller = build_context(QUESTION, docs, max_chars=char_count - 1)
        self.assertEqual([d["text"] for d in smaller["sources"]], [BODY])
        self.assertNotIn("tiny", smaller["prompt"])
        self.assertNotIn("group B", smaller["prompt"])
        self.assertLess(smaller["context_chars"], char_count)

    def test_duplicate_ids_and_same_text_do_not_create_extra_citations(self):
        docs = [hit(1, BODY), hit(2, BODY, "manual:p1#c001"), hit(3, BODY), hit(4, OTHER)]
        sources = build_context(QUESTION, docs)["sources"]
        self.assertEqual(
            [(r["ref"], r["id"]) for r in sources], [("S1", docs[0].id), ("S2", docs[3].id)]
        )

    def test_empty_candidate_list(self):
        result = build_context(QUESTION, [])
        self.assertEqual(result["sources"], [])
        self.assertEqual(json.loads(result["prompt"])["evidence"], [])


class CitationTests(unittest.TestCase):
    def setUp(self):
        self.sources = build_context(QUESTION, [hit(1, BODY), hit(2, OTHER)])["sources"]
        self.valid = {
            "status": "answered",
            "claims": [
                {
                    "text": "甲组示例区间为 12–34 U/L。",
                    "citations": [{"ref": "S1", "quote": "示例区间为 12–34 U/L"}],
                }
            ],
            "gap": "",
        }

    def test_three_states(self):
        partial = {**self.valid, "status": "partial", "gap": "缺少其他组的示例区间。"}
        insufficient = {"status": "insufficient", "claims": [], "gap": "当前没有足够的依据。"}
        for raw in (self.valid, partial, insufficient):
            with self.subTest(status=raw["status"]):
                self.assertEqual(validate_answer(raw, self.sources), raw)
        self.assertEqual(validate_answer(insufficient, []), insufficient)

    def test_every_citation_must_match_the_designated_source(self):
        for ref, quote in [
            ("S0", BODY),
            ("S3", BODY),
            ("[S1]", BODY),
            ("S2", BODY),
            ("S1", OTHER),
            ("S1", "   "),
            ("S1", ""),
            ("S1", "示例区间为 12–35 U/L"),
            ("S1", "模拟项目甲…适用于甲组"),
        ]:
            with self.subTest(ref=ref, quote=quote), self.assertRaises(ValueError):
                raw = deepcopy(self.valid)
                raw["claims"][0]["citations"].append({"ref": ref, "quote": quote})
                validate_answer(raw, self.sources)

    def test_no_uncited_claim_allowed(self):
        raw = deepcopy(self.valid)
        raw["claims"].append({"text": "一句没有引文的断言。", "citations": []})
        with self.assertRaises(ValueError):
            validate_answer(raw, self.sources)
        with self.assertRaises(ValueError):
            validate_answer(self.valid, [])

    def test_reject_inconsistent_status(self):
        for patch in (
            {"status": "unknown"},
            {"claims": []},
            {"gap": "无从确认。"},
            {"status": "partial"},
            {"status": "partial", "gap": "缺少材料。", "claims": []},
            {"status": "insufficient", "gap": "依据不足。"},
            {"status": "insufficient", "claims": []},
        ):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                validate_answer({**self.valid, **patch}, self.sources)
