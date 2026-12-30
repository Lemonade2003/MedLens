"""Synthetic documents only. No benchmark material, model or index required."""

import unittest

from langchain_core.documents import Document

from medlens.benchmark.expansion import expand

TERMS = {"en": ["ZQK", "Zeta marker"], "zh": ["泽塔标志物"], "intent": ["storage", "保存"]}


def _doc(text, header="", **metadata):
    return Document(
        page_content=f"{header}\n\n{text}",
        metadata={"context_header": header, "original_text": text, "organization": "Lab", **metadata},
    )


class ExpansionTests(unittest.TestCase):
    def test_english_boundaries_and_body_without_title(self):
        docs = {
            "header": _doc("Storage", "Zeta-marker"),
            "body": _doc("ＺＱＫ storage", "Other topic"),
            "zh": _doc("泽 塔标志物的保\n存", language="zh"),
            "mixed": _doc("ＺＱＫ的保存", language="zh"),
            "noise": _doc("azqk ZQK2 Zeta markers storage"),
        }
        hits = expand(TERMS, {}, docs, set())
        self.assertEqual(set(hits), {"body", "header", "zh", "mixed"})
        self.assertEqual(set(hits["header"]), {"english"})
        self.assertEqual(set(hits["body"]), {"english", "body"})
        self.assertEqual(set(hits["zh"]), {"body"})
        self.assertEqual(set(hits["mixed"]), {"body"})

    def test_known_and_filter_apply_before_neighbor_search(self):
        docs = {
            "known": _doc("ZQK", source_id="book", section=2, source="A"),
            "next": _doc("Note", source_id="book", section=3, source="A"),
            "remote": _doc("Note", source_id="book", section=4, source="A"),
            "other": _doc("Note", source_id="book", section=1, source="B"),
            "foreign": _doc("ZQK storage", source_id="book", section=3, source="A"),
            "outside": _doc("ZQK storage", source_id="book", section=7, source="A"),
            "leak": _doc("Note", source_id="book", section=8, source="A"),
        }
        docs["foreign"].metadata["organization"] = "Elsewhere"
        docs["outside"].metadata["collection"] = "excluded"
        for doc in docs.values():
            doc.metadata.setdefault("collection", "allowed")
        filters = {"organization": "Lab", "collection": "allowed"}
        hits = expand(TERMS, filters, docs, {"known"})
        self.assertEqual(hits, {"next": {"neighbor": 1}})

    def test_rows_require_same_table_and_supporting_text(self):
        docs = {
            "known": _doc("泽塔标志物", doc_id="manual", table_id="t1", row=3),
            "note": _doc("保存限制", doc_id="manual", table_id="t1", row=2),
            "unrelated": _doc("other", doc_id="manual", table_id="t1", row=4),
            "other_table": _doc("保存", doc_id="manual", table_id="t2", row=4),
            "other_doc": _doc("保存", doc_id="catalog", table_id="t1", row=4),
            "rows": _doc("ZQK", doc_id="web", section=1, table_number=1, row_start=2, row_end=3),
            "after": _doc("保存", doc_id="web", section=1, table_number=1, row_start=4),
            "second": _doc("保存", doc_id="web", section=1, table_number=2, row_start=4),
        }
        hits = expand(TERMS, {}, docs, {"known"})
        self.assertEqual(set(hits), {"note", "rows", "after"})
        self.assertEqual(set(hits["rows"]), {"english"})
        self.assertEqual(set(hits["note"]), {"neighbor"})
        self.assertEqual(set(hits["after"]), {"neighbor"})

    def test_order_invariant_bounded_with_independent_overlaps(self):
        docs = {
            str(i): _doc("ZQK storage", doc_id="one", parent_id="one:1", chunk_index=i)
            for i in range(1, 41)
        }
        hits = expand(TERMS, {}, docs, {"1"})
        self.assertEqual(hits, expand(TERMS, {}, dict(reversed(docs.items())), {"1"}))
        self.assertNotIn("1", hits)
        self.assertTrue(12 <= len(hits) <= 22)
        self.assertIn({"english", "body", "neighbor"}, [set(h) for h in hits.values()])
        for channel in ("english", "body", "neighbor"):
            ranks = sorted(h[channel] for h in hits.values() if channel in h)
            self.assertEqual(ranks, list(range(1, len(ranks) + 1)))

    def test_no_padding_or_empty_term_matches(self):
        docs = {"a": _doc("storage"), "b": _doc("ZQK"), "c": _doc("unrelated")}
        self.assertEqual(expand({"zh": ["", " "]}, {}, docs, set()), {})
        self.assertEqual(expand(TERMS, {}, docs, set()), {"b": {"english": 1}})
