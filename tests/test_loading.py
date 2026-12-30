"""Invariants for the audited local snapshot. Run after the full build."""

import csv
import json
import unittest
from collections import Counter
from functools import lru_cache
from pathlib import Path

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document

from medlens.loading import CorpusLoader
from medlens.loading.base import INPUT, NAMES, OUTPUT, Inventory, checksum, jsonl, read_json, sha, under
from medlens.loading.web import WebLoader


@unittest.skipUnless(
    (Path(__file__).resolve().parents[1] / "data/loaded/summary.json").is_file(),
    "Requires full local snapshot: data/loaded/summary.json",
)
class CorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary = read_json(OUTPUT / "summary.json")
        cls.docs = [Document(**x) for x in jsonl(OUTPUT / "documents.jsonl")]
        cls.index = {d.id: d for d in cls.docs}
        cls.cards = [d for d in cls.docs if d.metadata["collection"] == "ai_curated"]

    def test_langchain(self):
        self.assertIsInstance(CorpusLoader(), BaseLoader)
        item = next(WebLoader(Inventory(), "medlineplus").lazy_load())
        self.assertIsInstance(item, Document)
        self.assertEqual(item, self.index[item.id])

    def test_sources_and_integrity(self):
        self.assertEqual(len(self.index), len(self.docs))
        self.assertEqual(len(self.docs), self.summary["documents"])
        source = {x["doc_id"] for x in jsonl(INPUT / "sources.jsonl")}
        self.assertEqual(len(source), 548)
        self.assertEqual(
            {d.metadata["doc_id"] for d in self.docs if d.metadata["collection"] != "ai_curated"}, source
        )
        self.assertEqual({d.metadata["collection"] for d in self.docs}, set(NAMES))
        for f, h in self.summary["input_sha256"].items():
            self.assertEqual(checksum(INPUT / f), h, f)
        for f, h in self.summary["output_sha256"].items():
            self.assertEqual(checksum(OUTPUT / f), h, f)
        digest = lru_cache(None)(lambda path: checksum(under(INPUT, path)))
        for d in self.docs:
            m = d.metadata
            self.assertTrue(d.page_content.strip() and m["locator"] and m["heading"], d.id)
            self.assertNotIn("\ufffd", d.page_content, d.id)
            self.assertEqual(sha(d.page_content.encode()), m["text_sha256"])
            self.assertEqual(digest(m["path"]), m["original_sha256"])
            self.assertFalse(m["is_translation"])
            self.assertNotIn("translations/", m["path"])

    def test_web_body(self):
        med = [d for d in self.docs if d.metadata["collection"] == "medlineplus"]
        self.assertEqual(len(med), 2305)
        self.assertEqual(sum(len(d.metadata["tables"]) for d in med), 15)
        self.assertEqual(sum(d.metadata["doc_id"] == "mp-cea-test" for d in med), 7)
        for d in self.docs:
            if d.metadata["kind"] in ("section", "article"):
                self.assertNotIn('html PUBLIC "-//W3C', d.page_content, d.id)
                self.assertNotEqual(d.page_content.strip(), "Related Pages", d.id)
                self.assertTrue(d.metadata["selector"])
        china = [d for d in self.docs if d.metadata["collection"] == "china_web"]
        self.assertEqual(len({d.metadata["doc_id"] for d in china}), 33)
        self.assertTrue(all("element_types" in d.metadata for d in china))
        self.assertNotIn("药物基本知识", self.index["v2cn-qh-cbc:1"].page_content)

    def test_health3_join(self):
        health = [d for d in self.docs if d.metadata["collection"] == "health3"]
        self.assertEqual(len(health), 182)
        for k, count in [("units", 935), ("ranges", 264)]:
            table = read_json(INPUT / f"health3/raw/{k}.json")
            self.assertEqual(len(table), count)
            ids = []
            for d in health:
                m = d.metadata
                rows = m[k + "_rows"]
                self.assertEqual(m[k], [table[i - 1] for i in rows])
                self.assertTrue(all(row["biomarker_key"] == m["biomarker_key"] for row in m[k]))
                ids.extend(rows)
            self.assertEqual(sorted(ids), list(range(1, count + 1)))
        self.assertEqual(sum(not d.metadata["ranges"] for d in health), 70)
        self.assertEqual(sum(len(d.metadata["unit_review_rows"]) for d in health), 13)
        reviewed = {m["biomarker_key"]: m for d in health if (m := d.metadata)["unit_review_rows"]}
        for r in jsonl(INPUT / "health3/unit_review.jsonl"):
            m = reviewed[r["key"]]
            n = r["range_row"]
            self.assertIn(m["ranges_rows"][n - 1], m["unit_review_rows"])
            self.assertEqual(m["ranges"][n - 1]["unit_name"], r["range_unit"])
        self.assertEqual(self.index["h3-afp:indicator"].metadata["ranges"], [])

    def test_field_provenance(self):
        states = {(x["file"], x["record"]): x for x in jsonl(INPUT / "ai_curated/status.jsonl")}
        self.assertEqual(len(self.cards), len(states))
        corrected = []
        refs = 0
        for d in self.cards:
            m = d.metadata
            state = states.pop((m["path"].removeprefix("ai_curated/"), m["raw_record"]))
            self.assertEqual(state["concept_id"], m["concept_id"])
            self.assertEqual(
                set(m["dimensions"]), set(state["original_fields"] + state["use_correction_instead"])
            )
            for ref in m["evidence_refs"]:
                refs += 1
                key = ref["dimension"]
                self.assertEqual(d.page_content[ref["start"] : ref["end"]], ref["quote"])
                value = read_json(INPUT / ref["path"])[ref["record"] - 1]
                self.assertEqual(ref["corrected"], key in state["use_correction_instead"])
                self.assertEqual(ref["url"], value["url"])
                self.assertEqual(ref["quote"], value["text" if ref["corrected"] else key])
                if ref["corrected"]:
                    corrected.append(ref["record"])
                    self.assertEqual(ref["record"], state["corrections"][key]["record"])
                    self.assertEqual(ref["path"], "ai_curated/corrections.json")
        self.assertEqual((refs, sorted(corrected), len(states)), (431, list(range(1, 9)), 0))

    def test_page_accounting(self):
        pages = list(jsonl(OUTPUT / "pdf-pages.jsonl"))
        self.assertEqual(len(pages), 296)
        self.assertEqual(sum(p.get("disagreement", False) for p in pages), 6)
        self.assertEqual(
            [(p["source_id"], p["page"]) for p in pages if p["status"] != "loaded"], [("cn-bd-endo", 27)]
        )
        seen = Counter(
            (d.metadata["doc_id"], d.metadata["page"]) for d in self.docs if "page" in d.metadata
        )
        self.assertEqual(sum(seen.values()), 2866)
        for p in pages:
            self.assertEqual(p["documents"], seen[p["source_id"], p["page"]])

    def test_table_identity(self):
        tables = {x["id"]: x for x in jsonl(OUTPUT / "pdf-tables.jsonl")}
        self.assertEqual(len(tables), 302)
        self.assertEqual(
            set(tables), {d.metadata["table_id"] for d in self.docs if "table_id" in d.metadata}
        )
        for d in self.docs:
            m = d.metadata
            if m["kind"] != "table_row":
                continue
            tid = m["table_id"]
            t = tables[tid]
            self.assertEqual(m["headers"], t["headers"])
            self.assertEqual(m["values"], t["rows"][m["row"] - 1])
            for k, n in m["shared_from"].items():
                self.assertIn(tid + "r" + str(n), self.index)
                self.assertLess(n, m["row"])
                self.assertIsNone(t["cells"][m["row"] - 1][int(k) - 1])
            if m.get("previous_candidate"):
                prev = self.index[m["previous_candidate"]].metadata
                self.assertEqual(prev["doc_id"], m["doc_id"])
                self.assertEqual(prev["page"] + 1, m["page"])
        self.assertIn("WBC", self.index["cn-qd8:p47t1r2"].metadata["heading"])

    def test_view_and_exports(self):
        for name, attr in [("inventory", "documents"), ("review", "flagged")]:
            with (OUTPUT / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
                self.assertEqual(len(list(csv.DictReader(f))), self.summary[attr])
        html = (OUTPUT / "index.html").read_text(encoding="utf8")
        raw = html.split('<script id="payload" type="application/json">', 1)[1].split("</script>", 1)[0]
        self.assertNotIn("<", raw)
        payload = json.loads(raw)
        self.assertEqual([d["id"] for d in payload["rows"]], list(self.index))
        self.assertEqual(payload["documents"], self.summary["documents"])
        self.assertEqual(payload["flagged"], sum(bool(d.metadata["review_flags"]) for d in self.docs))
