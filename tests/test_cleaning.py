"""Loaded snapshot → curated documents → retrieval candidates, including all source offsets."""

import csv
import itertools
import re
import unittest
from collections import Counter
from pathlib import Path

from medlens.cleaning.pipeline import BASELINE, CHUNKS, CLEAN, LOADED
from medlens.loading.base import checksum, jsonl, read_json, sha


@unittest.skipUnless(
    (Path(__file__).resolve().parents[1] / "data/cleaned/summary.json").is_file(),
    "Requires full local snapshot: data/cleaned/summary.json",
)
class CleaningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = read_json(CLEAN / "summary.json")
        cls.source = {x["id"]: x for x in jsonl(LOADED / "documents.jsonl")}
        cls.clean = {x["id"]: x for x in jsonl(CLEAN / "documents.jsonl")}
        cls.records = {x["id"]: x for x in jsonl(CLEAN / "audit.jsonl")}
        cls.children = {x["id"]: x for x in jsonl(CHUNKS / "chunks.jsonl")}

    def test_frozen_snapshot_and_partition(self):
        self.assertEqual(self.s["baseline_sha256"], checksum(BASELINE / "chunks.jsonl"))
        self.assertTrue(self.s["baseline_matches_input"])
        self.assertEqual(self.s["input_sha256"], checksum(LOADED / "documents.jsonl"))
        for name, digest in self.s["output_sha256"].items():
            self.assertEqual(checksum(CLEAN / name), digest)
        self.assertEqual(self.records.keys(), self.source.keys())
        self.assertEqual(self.s["decisions"], dict(Counter(r["status"] for r in self.records.values())))
        self.assertEqual(
            set(self.clean), {k for k, v in self.records.items() if v["status"] in {"keep", "cleaned"}}
        )
        self.assertEqual(self.s["before"]["chunks"], 6745)
        self.assertEqual(self.s["after"]["chunks"], len(self.children))

    def test_exact_offsets_in_loaded_text(self):
        for key, d in self.clean.items():
            m = d["metadata"]
            body = self.source[key]["page_content"]
            spans = m["source_spans"]
            self.assertEqual(spans, self.records[key]["source_spans"])
            self.assertEqual(m["loaded_sha256"], sha(body.encode()))
            self.assertEqual(m["text_sha256"], sha(d["page_content"].encode()))
            self.assertTrue(all(0 <= a < b <= len(body) for a, b in spans))
            self.assertTrue(all(a[1] <= b[0] for a, b in itertools.pairwise(spans)))
            self.assertEqual("".join(body[a:b] for a, b in spans), d["page_content"], key)
            if m["cleaning_status"] == "keep":
                self.assertEqual(d["page_content"], body)
            if m.get("shared_from"):
                for row in m["shared_from"].values():
                    self.assertIn(m["table_id"] + "r" + str(row), self.source)
        for k, c in self.children.items():
            m = c["metadata"]
            parent = self.source[m["parent_id"]]["page_content"]
            self.assertEqual("".join(parent[a:b] for a, b in m["loaded_spans"]), m["original_text"], k)

    def test_page_geometry_and_row_isolation(self):
        self.assertEqual(self.s["footer_pages"], 90)
        self.assertNotIn("cn-qd8:p47", self.clean)
        self.assertNotIn("cn-qd8:p5", self.clean)
        self.assertIn("cn-qd8:p47t1r2", self.clean)
        for i in range(76, 81):
            d = self.clean["cn-qd8:p" + str(i)]
            self.assertGreater(len(d["page_content"]), 800)
            self.assertNotIn("咨询电话", d["page_content"])
        self.assertIn("临床医生", self.clean["cn-qd8:p99"]["page_content"])
        self.assertIn("08：00", self.clean["cn-qd8:p72t1r7"]["page_content"])
        self.assertIn("在有效期内使用", self.clean["v2cn-nhc-va:p8"]["page_content"])
        self.assertIn("参考范围", self.clean["cn-qd8:p82t1r4"]["page_content"])

    def test_clinical_cells_remain_or_are_reviewable(self):
        states = Counter()
        for key, d in self.source.items():
            m = d["metadata"]
            if m["kind"] != "table_row":
                continue
            for name, v in zip(m["headers"], m["values"]):
                if not v:
                    continue
                if "临床意义" in name:
                    states[self.records[key]["status"]] += 1
                if name in {
                    "参考范围",
                    "生物参考区间",
                    "可报告区间",
                    "正常参考范围（单位）",
                    "临床意义",
                    "临床意义和说明",
                    "检测方法",
                    "单位",
                    "标本类型及数量",
                }:
                    if key in self.clean:
                        self.assertIn(v, self.clean[key]["page_content"], key)
                    else:
                        self.assertEqual(self.records[key]["status"], "review", key)
        self.assertEqual(states["exclude"], 0)
        self.assertEqual(sum(states.values()), 1372)
        self.assertEqual(states["review"], 78)

    def test_html_projection_and_references(self):
        k = "v2ta-hbscreen:44"
        self.assertEqual(self.source[k]["metadata"]["tables"], self.clean[k]["metadata"]["tables"])
        self.assertNotIn("Suggested citation for this article", self.clean[k]["page_content"])
        self.assertIn("Clinical state | HBsAg", self.clean[k]["page_content"])
        self.assertIn("History/Examination |", self.clean[k]["page_content"])
        self.assertIn("BOX 1.", self.clean[k]["page_content"])
        k = "v2cn-jning:1"
        table = self.clean[k]["metadata"]["tables"][0]
        self.assertEqual(len(table), 221)
        self.assertEqual(
            [c["text"] for c in table[0]],
            ["序号", "项目名称", "标本类型及采集量", "方法学", "参考区间", "临床意义"],
        )
        self.assertEqual(self.clean["add-tg-nhs:3"]["page_content"], "Serum")

    def test_candidates_no_unattributed_drops(self):
        with (CHUNKS / "selection.csv").open(encoding="utf-8-sig", newline="") as f:
            audit = {v["id"]: v for v in csv.DictReader(f)}
        self.assertEqual(set(audit), set(self.children))
        self.assertEqual(dict(Counter(v["decision"] for v in audit.values())), self.s["candidate_audit"])
        represented = set()
        digests = set()
        for c in jsonl(CHUNKS / "indexable.jsonl"):
            self.assertFalse(c["metadata"].get("needs_source_context"))
            self.assertNotIn(c["metadata"]["text_sha256"], digests)
            digests.add(c["metadata"]["text_sha256"])
            for key in [c["id"], *c["metadata"]["equivalent_chunk_ids"]]:
                self.assertNotIn(key, represented)
                self.assertEqual(self.children[key]["page_content"], c["page_content"])
                self.assertEqual(audit[key]["canonical_id"], c["id"])
                represented.add(key)
        self.assertEqual(
            set(self.children) - represented,
            {k for k, c in self.children.items() if c["metadata"].get("needs_source_context")},
        )
        self.assertEqual(len(digests), self.s["eligible"]["chunks"])

    def test_no_known_noise_patterns(self):
        for key, pattern in self.s["patterns"].items():
            rx = re.compile(pattern, re.IGNORECASE | re.MULTILINE)
            self.assertGreater(self.s["before"]["hits"][key], 0)
            self.assertEqual(
                [c["id"] for c in self.children.values() if rx.search(c["page_content"])], [], key
            )
