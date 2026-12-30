"""Reference set contract, independent of API clients and inference."""

import unittest
from pathlib import Path

from medlens.benchmark import generation50 as gen


@unittest.skipUnless(
    (Path(__file__).resolve().parents[1] / "data/benchmark/pilot_v2/queries.jsonl").is_file(),
    "Requires full local snapshot: data/benchmark/pilot_v2/queries.jsonl",
)
class GenerationContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = gen.build()
        cls.rows = {q["id"]: q for q in cls.data["topics"]}

    def test_one_row_per_question_and_no_answers_in_public_export(self):
        public = list(gen.public_questions(self.data["topics"]))
        self.assertEqual([r["id"] for r in public], gen.IDS)
        self.assertTrue(all(set(r) == {"question", "id"} for r in public))
        self.assertEqual(len({r["question"] for r in public}), 50)
        self.assertEqual(self.data["stats"]["all"]["facts"], 66)
        self.assertEqual(self.data["stats"]["all"]["no_seed"], [])
        self.assertEqual(sum(len(t["arms"]) for t in self.rows.values()), 150)

    def test_support_syntax(self):
        self.assertEqual(gen.parse_support("1:3+4:2,6"), ((1, 3), (4, 2), (4, 6)))
        for bad in ["1:0", "1:1,1", "S1.1", "1:2+1:2", "1:-1", "", "1:3,", "1:2+", "0.1"]:
            with self.subTest(spec=bad), self.assertRaises(ValueError):
                gen.parse_support(bad)

    def test_required_members_and_failure_modes(self):
        part = {
            "refs": {"A": "S1.2", "B": None, "C": None},
            "in_chunk": {"A": True, "B": True, "C": False},
        }
        ev = {
            "one": part,
            "two": {"refs": dict.fromkeys(gen.ARMS, "S2.1"), "in_chunk": dict.fromkeys(gen.ARMS, True)},
        }

        def state(a):
            return gen.group_state(["one", "two"], ev, a)

        self.assertTrue(state("A")["complete"])
        self.assertEqual(state("B")["missing"], [{"id": "one", "cause": "omitted"}])
        self.assertEqual(state("C")["missing"], [{"id": "one", "cause": "not_selected"}])
        self.assertEqual(gen.status([True, False]), "partial")
        self.assertEqual(gen.status([False]), "insufficient")
        self.assertEqual(gen.status([True, True]), "answered")
        with self.assertRaises(ValueError):
            gen.status([])

    def test_regression_without_seed_injection(self):
        q = self.rows["P06"]
        self.assertTrue(q["corpus_answerable"])
        self.assertEqual(q["seed"]["rank"], 8)
        for a in gen.ARMS:
            self.assertEqual(q["arms"][a]["expected"], "insufficient")
            self.assertEqual(q["arms"][a]["missing"], ["P06.F1"])
            self.assertTrue(q["contrast"]["parts"][0]["refs"][a])
        self.assertIsNone(self.rows["P02"]["seed"]["rank"])

    def test_cross_chunk_and_compression(self):
        for fact in self.rows["T05"]["facts"]:
            self.assertTrue(
                any(
                    g["states"]["A"]["complete"] and not g["states"]["B"]["complete"]
                    for g in fact["groups"]
                )
            )
            self.assertTrue(
                any(
                    g["states"]["B"]["complete"] and set(g["states"]["B"]["refs"]) == {"S1.3", "S4.2"}
                    for g in fact["groups"]
                )
            )
        for key in ("P15", "T04", "T06"):
            q = self.rows[key]
            self.assertLess(q["arms"]["B"]["complete_groups"], q["arms"]["A"]["complete_groups"])
            self.assertEqual(q["arms"]["B"]["expected"], "answered")

    def test_scope_and_independent_facts(self):
        t = self.rows["T13"]
        self.assertEqual(len(t["facts"]), 1)
        self.assertTrue({"性别", "年龄", "上限", "下限", "单位"} <= t["constraints"].keys())
        self.assertTrue(all(s["source"] == t["required_source"] for s in t["sources"]))
        self.assertEqual(len(self.rows["T16"]["facts"]), 2)
        self.assertEqual(len(self.rows["T26"]["facts"]), 2)
        self.assertEqual(len(self.rows["P11"]["facts"]), 3)
        self.assertEqual(len(self.rows["T21"]["facts"]), 1)
        self.assertIn("T29", self.data["stats"]["all"]["ai_only"])

    def test_no_reused_slot_or_duplicate_groups(self):
        for q in self.rows.values():
            parts = {t["id"]: t for s in q["sources"] for t in s["parts"]}
            for a in gen.ARMS:
                visible = [p["refs"][a] for p in parts.values() if p["refs"][a]]
                self.assertEqual(len(visible), len(set(visible)))
                for f in q["facts"]:
                    for g in f["groups"]:
                        refs = [parts[k]["refs"][a] for k in g["members"]]
                        self.assertEqual(all(refs), g["states"][a]["complete"])
                        self.assertEqual(g["states"][a]["refs"], list(filter(bool, refs)))
                        self.assertEqual(g["id"] in q["arms"][a]["support"][f["id"]], all(refs))
        self.assertTrue(
            any(
                p["refs"]["B"] != p["refs"]["C"] for s in self.rows["P02"]["sources"] for p in s["parts"]
            )
        )

    def test_contrasts_do_not_replace_references(self):
        examples = [q for q in self.rows.values() if q["contrast"]]
        self.assertEqual(len(examples), 14)
        for q in examples:
            ex = q["contrast"]
            ids = {f"{ex['chunk_id']}@{p['start']}-{p['end']}" for p in ex["parts"]}
            self.assertFalse(all(any(set(g["members"]) <= ids for g in f["groups"]) for f in q["facts"]))
