"""Cross-check each saved child against its actual parent and the BGE-M3 input ids."""

import unittest
from collections import defaultdict
from pathlib import Path

from langchain_core.documents import Document
from tokenizers import Tokenizer

from medlens.chunking import Chunker
from medlens.chunking.pipeline import CLEANED as LOADED
from medlens.chunking.pipeline import OUTPUT
from medlens.chunking.tables import html_spans
from medlens.chunking.text import TOKENIZER
from medlens.loading.base import checksum, jsonl, read_json, sha


@unittest.skipUnless(
    (Path(__file__).resolve().parents[1] / "data/chunks/summary.json").is_file(),
    "Requires full local snapshot: data/chunks/summary.json",
)
class ChunkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stats = read_json(OUTPUT / "summary.json")
        cls.parents = {d["id"]: d for d in jsonl(LOADED / "documents.jsonl")}
        cls.children = defaultdict(list)
        cls.ids = []
        for child in jsonl(OUTPUT / "chunks.jsonl"):
            c = Document(**child)
            cls.children[c.metadata["parent_id"]].append(c)
            cls.ids.append(c.id)
        cls.engine = Chunker()
        cls.tok = Tokenizer.from_file(str(TOKENIZER))
        cls.tok.no_truncation()
        cls.tok.no_padding()

    def test_snapshot_and_parent_coverage(self):
        self.assertEqual(set(self.parents), set(self.children))
        self.assertEqual(len(self.ids), len(set(self.ids)))
        self.assertEqual(len(self.ids), self.stats["chunks"])
        self.assertEqual(self.stats["parents"], read_json(LOADED / "summary.json")["documents"])
        self.assertEqual(self.stats["input_sha256"], checksum(LOADED / "documents.jsonl"))
        self.assertEqual(self.stats["tokenizer_sha256"], checksum(TOKENIZER))
        for path, digest in self.stats["output_sha256"].items():
            self.assertEqual(checksum(OUTPUT / path), digest)

    def test_reassemble_all_parent_texts(self):
        for pid, parts in self.children.items():
            parent = self.parents[pid]
            source = parent["page_content"]
            cursor = 0
            recovered = []
            for i, c in enumerate(parts, 1):
                m = c.metadata
                self.assertEqual((i, len(parts)), (m["chunk_index"], m["chunk_count"]))
                a, b = m["start_char"], m["end_char"]
                self.assertTrue(0 <= a <= cursor < b <= len(source), c.id)
                raw = source[a:b]
                self.assertTrue(raw.strip(), c.id)
                self.assertEqual(raw, m["original_text"], c.id)
                self.assertEqual(m["context_header"] + "\n\n" + raw.strip(), c.page_content, c.id)
                self.assertEqual(sha(c.page_content.encode()), m["text_sha256"])
                for key in [
                    "doc_id",
                    "collection",
                    "path",
                    "source_url",
                    "original_sha256",
                    "review_flags",
                    "locator",
                    "title",
                    "heading",
                ]:
                    self.assertEqual(m[key], parent["metadata"][key])
                overlap = len(self.tok.encode(source[a:cursor], add_special_tokens=False).ids)
                self.assertEqual(overlap, m["overlap_tokens"], c.id)
                self.assertLessEqual(overlap, 48)
                if overlap:
                    self.assertIn(m["chunk_strategy"], {"recursive", "pdf_field_text", "web_text"})
                recovered.append(raw[cursor - a :])
                cursor = b
            self.assertEqual("".join(recovered), source, pid)

    def test_independent_encoding_including_special_tokens(self):
        for pid, parts in self.children.items():
            d = self.parents[pid]
            m = d["metadata"]
            head = "\n".join(dict.fromkeys([m["title"].strip(), m["heading"].strip()]))
            entire = head + "\n\n" + d["page_content"]
            fits = len(self.tok.encode(entire).ids) <= 512
            self.assertEqual(len(parts) == 1, fits, pid)
            if fits:
                self.assertEqual(parts[0].page_content, entire, pid)
            for c in parts:
                count = len(self.tok.encode(c.page_content, add_special_tokens=True).ids)
                self.assertTrue(2 < count <= 512, c.id)
                self.assertEqual(count, c.metadata["token_count"])
                self.assertTrue(c.page_content.startswith(head + "\n"), c.id)
        self.assertEqual(len(self.children["mp-cea-test:7"]), 1)

    def test_html_row_integrity(self):
        for pid, parent in self.parents.items():
            body = parent["page_content"]
            for _, left, right, _, _ in html_spans(body, parent["metadata"].get("tables", [])):
                for part in self.children[pid]:
                    m = part.metadata
                    for cut in (m["start_char"], m["end_char"]):
                        if left < cut < right:
                            self.assertIn("\n", body[cut - 1 : cut + 1], part.id)
        # A rowspan ties rows 34 through 38 to the same item, including different sample types.
        longtable = self.children["v2cn-jning:1"]
        rows = []
        for c in longtable:
            m = c.metadata
            self.assertEqual(m["overlap_tokens"], 0)
            rows.extend(t["row"] for t in m["row_layout"])
        self.assertEqual(rows, list(range(2, 222)))
        item = next(d for d in longtable if d.metadata["row_start"] == 34)
        self.assertEqual(item.metadata["row_end"], 38)
        self.assertIn("钾测定", item.metadata["original_text"])
        self.assertIn("＞ 18 岁", item.metadata["original_text"])
        gaps = [d.metadata["row_start"] for d in longtable if d.metadata.get("needs_source_context")]
        self.assertEqual(gaps, [32, 73, 90, 104, 197])
        self.assertEqual(
            sum(x.metadata["chunk_strategy"] == "html_table" for x in self.children["v2ta-hbscreen:44"]),
            2,
        )

    def test_pdf_links_and_boundaries(self):
        for pid, d in self.parents.items():
            pm = d["metadata"]
            if pm["collection"] != "china_pdf":
                continue
            for c in self.children[pid]:
                m = c.metadata
                for key in [
                    "page",
                    "row",
                    "table",
                    "table_id",
                    "shared_from",
                    "previous_candidate",
                    "bbox",
                ]:
                    self.assertEqual(m.get(key), pm.get(key), c.id)
                if m["chunk_strategy"] == "pdf_grid":
                    self.assertEqual(m["overlap_tokens"], 0)
                    lines = d["page_content"].splitlines()
                    self.assertEqual(
                        m["original_text"].splitlines(), lines[m["row_start"] - 1 : m["row_end"]]
                    )
        self.assertGreater(len(self.children["cn-qd8:p48t1r2"]), 1)

    def test_ai_attribution_and_health_links(self):
        n = 0
        for pid, d in self.parents.items():
            pm = d["metadata"]
            if pm["collection"] == "ai_curated":
                self.assertEqual(len(self.children[pid]), 1)
                m = self.children[pid][0].metadata
                for ref in m["evidence_refs"]:
                    self.assertEqual(ref["quote"], m["original_text"][ref["start"] : ref["end"]])
                    n += ref["corrected"]
            if pm["collection"] == "health3":
                for part in self.children[pid]:
                    for key in ("biomarker_key", "units_rows", "ranges_rows", "unit_review_rows"):
                        self.assertEqual(part.metadata[key], pm[key])
        self.assertEqual(n, 8)

    def test_unseen_tight_and_repeated_boundaries(self):
        for raw in [
            "a longer laboratory description. " * 340,
            "重复检测。" * 750,
            "结果" * 1800,
            "A result of 3.15 mg/L.\n\n" * 125,
            "short text",
        ]:
            doc = Document(
                id="fixture",
                page_content=raw,
                metadata={
                    "doc_id": "test",
                    "title": "指标",
                    "heading": "项目",
                    "kind": "article",
                    "text_sha256": sha(raw.encode()),
                },
            )
            parts = self.engine.split(doc)
            self.assertEqual(parts, self.engine.split(doc))
            end = 0
            for part in parts:
                self.assertLessEqual(len(self.tok.encode(part.page_content).ids), 512)
                self.assertLessEqual(part.metadata["start_char"], end)
                end = part.metadata["end_char"]
            self.assertEqual(end, len(raw))
        doc.metadata["text_sha256"] = "changed"
        with self.assertRaises(ValueError):
            self.engine.split(doc)
