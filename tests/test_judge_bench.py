"""JudgeBench invariants and small analytic controls. No credential, model or output cache needed."""

import unittest
from pathlib import Path
from unittest.mock import patch

from medlens.benchmark import judge_bench as b
from medlens.benchmark import judge_metrics as m
from medlens.benchmark import judge_run as j
from medlens.benchmark.judge_report import freeze
from medlens.benchmark.quality_judge import SUPPORT


@unittest.skipUnless(
    (Path(__file__).resolve().parents[1] / "data/benchmark/generation50/references.jsonl").is_file(),
    "Requires full local snapshot: data/benchmark/generation50/references.jsonl",
)
class JudgeBenchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.all, cls.scenarios = b.suite()
        cls.by_id = {r["id"]: r for r in cls.all}

    def test_partitions(self):
        files, counts = freeze()
        self.assertEqual(len(files), 6)
        self.assertEqual([counts[k]["questions"] for k in ("dev", "regression", "holdout")], [20, 3, 27])
        self.assertEqual(len(self.all), 140)
        self.assertEqual(len(self.scenarios), 36)
        self.assertEqual(sum(r["tier"] == "review" for r in self.all), 4)

    def test_holdout_locked(self):
        row = b.suite(True)[0][0]
        with self.assertRaises(ValueError):
            j.evaluate(j.Ledger(), {}, row)
        with self.assertRaises(ValueError):
            m.report([row], [])

    def test_blind(self):
        req = []

        class Stub:
            def run(_, stage, system, data, validate):
                req.append(data)
                return validate({"checks": [["U1", "unsupported", [], "没给定位关系"]]}), "local"

        j.entailed(Stub(), self.by_id["P06.w1"], "citation")
        self.assertEqual(req[0].keys(), {"question", "atoms", "evidence"})
        self.assertEqual(req[0]["evidence"][0].keys(), {"source", "title", "heading", "lines"})
        self.assertEqual(req[0]["evidence"][0]["lines"][0][0], 1)
        self.assertNotIn("w1", str(req[0]))

    def test_no_network(self):
        with patch.object(j, "ask") as ask:
            with self.assertRaisesRegex(ValueError, "Missing J0"):
                j.Ledger().run("absent", SUPPORT, {"question": "x", "evidence": [], "atoms": {}}, dict)
            with self.assertRaisesRegex(ValueError, "Unexpected scoring fields"):
                j.Ledger(True).run("test", SUPPORT, {"expected": True}, dict)
            ask.assert_not_called()

    def test_interventions(self):
        for r in self.all:
            anchor = self.by_id[r["base"]]
            self.assertEqual(r["qid"], anchor["qid"])
            self.assertEqual(r["fid"], anchor["fid"])
            if r["kind"] in ("paraphrase", "english") or r["id"].split(".")[1].startswith("m"):
                self.assertEqual(r["evidence"], anchor["evidence"])
                self.assertNotEqual(r["claim"], anchor["claim"])
            elif r["kind"] == "source":
                self.assertEqual(
                    [s["text"] for s in r["evidence"]], [s["text"] for s in anchor["evidence"]]
                )
                self.assertTrue(all(s["source"] != s["original_source"] for s in r["evidence"]))
            else:
                self.assertEqual(anchor["claim"], r["claim"])
            if r["kind"] == "reorder":
                self.assertEqual(r["refs"], anchor["refs"][::-1])
            if r["kind"] == "extra":
                self.assertEqual(r["refs"], anchor["refs"] + ["S99.1"])

    def test_fixed_labels(self):
        self.assertEqual(self.by_id["P06.w1"]["expected"], "unsupported")
        self.assertEqual(self.by_id["P16.w2"]["expected"], "unsupported")
        self.assertEqual(self.by_id["T13.w1"]["tier"], "review")
        self.assertEqual(self.by_id["T13.w2"]["expected"], "unsupported")
        self.assertEqual(len([r for r in self.all if r["trials"] == 3]), 12)

    def test_paired_when_everything_rejected(self):
        rows = [{**self.by_id[k], "predicted": "unsupported"} for k in ("P06.ok", "P06.w1")]
        t = m.simple(rows, {s["id"]: s for s in rows})
        self.assertEqual(t["recall"], 1)
        self.assertEqual(t["paired_rate"], 0)
        self.assertEqual(t["fpr"], 1)
        self.assertAlmostEqual(t["f1"], 2 / 3)

    def test_two_vs_four(self):
        self.assertEqual(m.verdict("contradicted", "partial"), "tp")
        self.assertEqual(m.verdict("partial", "supported"), "fn")
        self.assertEqual(m.verdict("supported", "unsupported"), "fp")
        self.assertEqual(m.verdict("supported", "supported"), "tn")
        t = m.categories([("partial", "contradicted"), ("supported", "supported")], b.LABELS)
        self.assertEqual(t["hits"], 1)
        self.assertAlmostEqual(t["macro_f1"], 1 / 3)
        self.assertIsNone(t["classes"]["unsupported"]["f1"])

    def test_empty_and_kappa(self):
        self.assertIsNone(m.binary({})["recall"])
        self.assertIsNone(m.categories([], b.LABELS)["kappa"])
        self.assertEqual(m.categories([(x, x) for x in b.LABELS], b.LABELS)["kappa"], 1)
        self.assertEqual(m.binary({"fp": 2, "fn": 2})["f1"], 0)

    def test_bootstrap_and_review_exclusion(self):
        rows = [
            {
                **r,
                "predicted": r["expected"] if r["tier"] != "review" else "supported",
                "truth": None,
                "repeats": [],
            }
            for r in self.all
        ]
        score = m.summarize(rows, [], rounds=25)
        self.assertEqual(score["headline"]["n"], 136)
        self.assertEqual(score["headline"]["paired_rate"], 1)
        self.assertEqual(score["dev_cluster_bootstrap_95"]["f1"], {"lo": 1, "hi": 1, "valid": 25})

    def test_known_status_and_empty_answer(self):
        cards = b.records()
        self.assertEqual(
            {s["expected"] for s in self.scenarios}, {"answered", "partial", "insufficient"}
        )
        s = next(r for r in self.scenarios if not r["claims"])
        with patch.object(j, "ask") as ask:
            r = j.scenario(j.Ledger(), cards, s)
            ask.assert_not_called()
        self.assertEqual(r["predicted"], [])
        self.assertIsNone(r["reference_call"])
        for s in self.scenarios:
            self.assertEqual(
                s["available"], b.available(cards[s["qid"]], [e["span"] for e in s["evidence"]])
            )
