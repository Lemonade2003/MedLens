"""Smoke checks should run with only a small exported fixture, without a model or corpus."""

import json
import tempfile
import unittest
from pathlib import Path

from medlens.benchmark.smoke import ROUTES, smoke


class SmokeTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.folder / "beir/qrels").mkdir(parents=True)
        self.queries = [{"_id": qid, "text": "问题" + qid} for qid in ("P01", "P02", "P03")]
        # Reverse the JSONL order. A seed without a route must never add a result.
        self.pool = [
            {"query_id": "P01", "chunk_id": f"c{i}", "provenance": {r: i for r in ROUTES}}
            for i in range(11, 0, -1)
        ]
        self.pool.extend(
            [
                {"query_id": "P02", "chunk_id": "c3", "provenance": {"raw_faiss": 1, "seed": True}},
                {"query_id": "P03", "chunk_id": "c3", "provenance": {"seed": True}},
            ]
        )
        self.qrels = ["query-id\tcorpus-id\tscore"]
        self.qrels.extend(f"{r['query_id']}\t{r['chunk_id']}\t0" for r in self.pool)

    def run_check(self):
        for name, records in (("beir/queries.jsonl", self.queries), ("pool.jsonl", self.pool)):
            text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records)
            (self.folder / name).write_text(text, encoding="utf8")
        (self.folder / "beir/qrels/dev.tsv").write_text("\n".join(self.qrels), encoding="utf-8-sig")
        return smoke(self.folder)

    def test_top_5_and_10_short_lists_empty_lists_and_judged_zero(self):
        report = self.run_check()
        self.assertEqual(report["queries"], 3)
        self.assertEqual(report["pool_pairs"], 13)
        self.assertEqual(report["qrels"], 13)
        self.assertEqual(set(report["routes"]), set(ROUTES))
        for route in ROUTES:
            extra = int(route == "raw_faiss")
            for k in (5, 10):
                self.assertEqual(
                    report["routes"][route][f"@{k}"],
                    {"queries_with_hits": 1 + extra, "ranked": k + extra, "judged": k + extra},
                )
        json.dumps(report, allow_nan=False)

    def test_invalid_ranks_and_duplicate_pairs(self):
        for rank, message in [
            (True, "Invalid"),
            (0, "Invalid"),
            (1.5, "Invalid"),
            (1, "Duplicate"),
            (15, "gap"),
        ]:
            with self.subTest(rank=rank), self.assertRaisesRegex(ValueError, message):
                self.pool[0]["provenance"]["raw_bm25"] = rank
                self.run_check()
        self.pool[0]["provenance"]["raw_bm25"] = 11
        self.pool.append(self.pool[0])
        with self.assertRaisesRegex(ValueError, "Duplicate pool"):
            self.run_check()

    def test_qrels_pair_membership_is_per_query(self):
        # P02 and P03 refer to the same chunk. The P03 label cannot cover P02.
        missing = self.qrels.pop(-2)
        with self.assertRaisesRegex(ValueError, "Unjudged result: raw_faiss@5"):
            self.run_check()
        self.qrels.append(missing)
        self.qrels[2] = "P01\tother\t2"
        with self.assertRaisesRegex(ValueError, "Unjudged result: raw_bm25@10"):
            self.run_check()
        self.qrels[2] = "P01\tc10\t2"
        self.qrels.pop(1)
        with self.assertRaisesRegex(ValueError, "pairs differ"):
            self.run_check()

    def test_malformed_export(self):
        for row, message in [
            ("P01\tc1\t1", "Duplicate qrels"),
            ("P01\tc12\t3", "grade"),
            ("invalid\tc12\t1", "Invalid qrels IDs"),
            ("P01\t\t0", "Invalid qrels IDs"),
            ("P01 c12 2", "Invalid qrels row"),
        ]:
            self.qrels.append(row)
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, message):
                self.run_check()
            self.qrels.pop()
        self.queries.append(self.queries[0])
        with self.assertRaisesRegex(ValueError, "duplicate query"):
            self.run_check()
        self.queries.pop()
        self.qrels[0] = "query-id,corpus-id,score"
        with self.assertRaisesRegex(ValueError, "TSV header"):
            self.run_check()
