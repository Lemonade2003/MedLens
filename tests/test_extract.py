"""Synthetic evidence fixtures. No network, live corpus or inference required."""

import json
import unittest
from copy import deepcopy
from unittest.mock import Mock, patch

from langchain_core.documents import Document

from medlens.chunking.text import join
from medlens.qa import evidence, extract


def fixture():
    left = "实习一。说明二。🪴正文三。四。五。"
    right = "六。七。八。九。十。十一。十二。"
    raw = left + right
    loaded = "H" + left + "删去内容" + right
    clean = "H" + raw
    start = loaded.index(right)
    header = "标题"
    body = join(header, raw)
    return Document(
        id="test",
        page_content=body,
        metadata={
            "original_text": raw,
            "context_header": header,
            "start_char": 1,
            "end_char": len(clean),
            "kind": "article",
            "parent_id": "parent",
            "path": "demo",
            "rerank": {"rank": 2},
            "mmr": {"rank": 1},
            "loaded_spans": [[1, 1 + len(left)], [start, len(loaded)]],
            "original_sha256": "unused",
            "text_sha256": extract.digest(body),
            "loaded_sha256": extract.digest(loaded),
            "parent_text_sha256": extract.digest(clean),
            "token_count": len(body),
            "private": "not-a-prompt",
        },
    ), {"cleaned": {"parent": clean}, "loaded": {"parent": loaded}}


def response(*refs):
    return {"status": "answered", "claims": [{"text": "例句。", "evidence_ids": list(refs)}], "gap": ""}


class TestExtract(unittest.TestCase):
    def setUp(self):
        self.doc, self.bodies = fixture()
        self.enterContext(patch.object(extract, "bodies", side_effect=self.bodies.__getitem__))
        self.enterContext(
            patch.object(
                extract,
                "source_links",
                return_value={
                    "source": "例",
                    "local_href": "private/path",
                    "locator": "行一",
                    "title": "样例",
                },
            )
        )
        self.enterContext(patch.object(extract, "Budget", return_value=Mock(count=len)))
        self.scorer = Mock()
        self.scorer.score.return_value = [0, 0, 9, 0, 0, 0, 0, 0, 0, 8, 0, 0]
        self.obj = extract.Extractor(self.scorer)

    def packet(self):
        with patch.object(extract, "LONG", 0):
            return self.obj.build("练习问题", [self.doc, self.doc])

    def test_offsets_and_safe_projection(self):
        ctx = self.packet()
        (s,) = ctx["sources"]
        self.assertEqual((s["rerank_rank"], s["mmr_rank"]), (2, 1))
        self.assertEqual([p["no"] for p in s["spans"]], [2, 3, 4, 9, 10, 11])
        payload = json.loads(ctx["prompt"])["evidence"][0]
        self.assertEqual(list(payload["spans"])[-3:], ["S1.9", "S1.10", "S1.11"])
        for forbidden in ("private", "not-a-prompt", "删去内容", "实习一", "十二", "rerank"):
            self.assertNotIn(forbidden, ctx["prompt"])
        claims = evidence.bind(response("S1.3", "S1.10"), ctx)["claims"]
        self.assertEqual([c["quote"] for c in claims[0]["citations"]], ["🪴正文三。", "十。"])
        self.assertEqual(s["spans"][-1]["loaded_start"] - s["spans"][-1]["parent_start"], 4)

    def test_cleaning_break_in_sentence(self):
        parts = extract.units(
            {
                "original_text": "甲乙丙丁",
                "loaded_spans": [[0, 2], [7, 9]],
                "start_char": 0,
                "kind": "article",
            }
        )
        self.assertEqual([(p["text"], p["loaded_start"]) for p in parts], [("甲乙", 0), ("丙丁", 7)])

    def test_reject_dropped_duplicate_heading_and_missing(self):
        ctx = self.packet()
        for ids in (["S1.1"], ["S1"], ["S1.2", "S1.2"], ["S2.2"], [], ["标题"]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                evidence.bind(response(*ids), ctx)
        raw = response("S1.2")
        raw["claims"][0]["quote"] = "模型杜撰"
        with self.assertRaises(ValueError):
            evidence.bind(raw, ctx)

    def test_tampering(self):
        ctx = self.packet()
        for field in ("start", "parent_end", "loaded_start", "text"):
            altered = deepcopy(ctx)
            altered["sources"][0]["spans"][0][field] = 0
            with self.subTest(field=field), self.assertRaises(ValueError):
                evidence.bind(response("S1.2"), altered)
        self.bodies["loaded"]["parent"] += "变更"
        with self.assertRaises(ValueError):
            evidence.bind(response("S1.2"), ctx)

    def test_short_full_and_budget(self):
        a = self.obj.build("例子", [self.doc])
        b = self.obj.build("例子", [self.doc], compress=False)
        self.scorer.score.assert_not_called()
        self.assertEqual(a["prompt"], b["prompt"])
        self.assertEqual(len(a["sources"][0]["spans"]), 12)
        c = self.obj.build("例子", [self.doc], max_chars=len(a["prompt"]) - 1)
        self.assertEqual(c["sources"], [])
        with patch.object(evidence, "json_call") as api:
            self.assertEqual(evidence.generate(c)["status"], "insufficient")
            api.assert_not_called()

    def test_range_and_dependency(self):
        parts = [{"text": t} for t in ["检验项目 甲", "年龄 8", "参考区间 男", "参考区间 女", "无关"]]
        keep, rule = extract.choose("参考区间", {"kind": "table_row"}, parts, [0, 1, 2, 3, 9])
        self.assertEqual((keep, rule), ({0, 1, 2, 3}, "range_fields"))
        parts = [
            {"text": t}
            for t in ["A.", "B.", "Measuring these levels.", "However, ...", "Other.", "D.", "E."]
        ]
        keep, _ = extract.choose("Q", {"kind": "section"}, parts, [9, 0, 0, 0, 0, 0, 8])
        self.assertEqual(keep, {0, 1, 2, 3, 5, 6})

    def test_ask_reuses_scorer_and_retries_invalid_ids(self):
        engine = Mock(scorer=self.scorer)
        engine.retrieve.return_value = ({"question": "例子"}, [self.doc])
        with (
            patch.object(extract, "LONG", 0),
            patch.object(evidence, "plan_question", return_value={"question": "例子"}),
            patch.object(
                evidence, "json_call", side_effect=[(response("S1.1"), {}), (response("S1.3"), {})]
            ) as api,
        ):
            row = evidence.ask_evidence("例子", engine=engine, mmr_lambda=0.75)
        self.assertEqual(api.call_count, 2)
        self.assertEqual(row["attempts"], 2)
        engine.retrieve.assert_called_once_with({"question": "例子"}, mmr_lambda=0.75)
        self.scorer.score.assert_called_once()

    def test_same_chunk_across_arms_keeps_units_not_slot_number(self):
        from medlens.benchmark.extract_run import align

        b = self.packet()
        c = self.obj.build("练习问题", [self.doc], compress=False)
        s = c["sources"][0]
        s["ref"] = "S3"
        align(c, b)
        self.assertTrue(s["batch_changed"])
        self.assertEqual(
            [p["ref"] for p in s["spans"]], ["S3.2", "S3.3", "S3.4", "S3.9", "S3.10", "S3.11"]
        )
        self.assertEqual(b["sources"][0]["spans"][0]["ref"], "S1.2")
        self.assertNotIn("S1.", c["prompt"])
        self.assertEqual(len(c["prompt"]), c["context_chars"])
        c["question"] = "不同的问题"
        with self.assertRaises(ValueError):
            align(c, b)
