"""Network-free checks for the generation evaluation pipeline."""

import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from medlens.benchmark import quality_judge as judge
from medlens.benchmark.quality_eval import audit, interval_check, match_interval


@unittest.skipUnless(
    (Path(__file__).resolve().parents[1] / "data/benchmark/extract50/answers.json").is_file(),
    "Requires full local snapshot: data/benchmark/extract50/answers.json",
)
class TestQualityJudge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.jobs = {(q["id"], q["arm"]): q for q in judge.dataset()}

    def test_snapshot(self):
        self.assertEqual(len(self.jobs), 18)
        self.assertEqual(sum(len(j["card"]["facts"]) for j in self.jobs.values()), 24)
        self.assertEqual(sum(len(j["answer"]["claims"]) for j in self.jobs.values()), 31)
        self.assertEqual(
            sum(len(c["citations"]) for j in self.jobs.values() for c in j["answer"]["claims"]), 51
        )
        self.assertEqual(len({j["request"] for j in self.jobs.values()}), 14)

    def test_no_requests_offline(self):
        with patch.object(judge, "ask") as transport:
            with self.assertRaisesRegex(ValueError, "Missing cached judgment"):
                judge.Judge().run("test_missing", "system", {"offline": True}, dict)
            transport.assert_not_called()

    def test_split(self):
        with self.assertRaises(ValueError):
            judge.split_result({"units": [["A", "A"]]}, [{}])
        with self.assertRaises(ValueError):
            judge.split_result({"units": [[]]}, [{}])
        self.assertEqual(
            judge.split_result({"units": [["X"], ["X"]]}, [{}, {}])[-1],
            {"id": "U2", "text": "X", "claim": 2},
        )

    def test_merge_scoped(self):
        claims = [
            {"text": "15 岁在 13-18 岁的参考区间为 6-29 U/L。"},
            {"text": "指标可见于甲、乙。"},
            {"text": "指标可见于丙。"},
        ]
        draft = judge.split_result(
            {
                "units": [
                    ["15 岁在 13-18 岁", "参考区间为 6-29 U/L"],
                    ["指标可见于甲", "指标可见于乙"],
                    ["指标可见于丙"],
                ]
            },
            claims,
        )
        self.assertEqual(
            [a["text"] for a in judge.normalize_units(draft, claims)],
            [claims[0]["text"], "指标可见于甲、乙", "指标可见于丙"],
        )

    def test_interval(self):
        job = deepcopy(self.jobs["T13", "B"])
        self.assertTrue(interval_check(job)["matched"])
        c = job["card"]["constraints"]
        for x in ("6–29 U/L", "6 至 29 Ｕ／Ｌ"):
            self.assertTrue(match_interval(x, c), x)
        for x in ("16-29 U/L", "6-29 U/L/s", "6.6-29 U/L", "6–30 U/L", "6-29 mg/L"):
            self.assertFalse(match_interval(x, c), x)
        job["answer"]["claims"][0]["text"] = job["answer"]["claims"][0]["text"].replace("女生", "男生")
        self.assertFalse(interval_check(job)["matched"])
        job = deepcopy(self.jobs["T13", "A"])
        job["answer"]["claims"][0]["citations"].pop(0)
        self.assertFalse(interval_check(job)["matched"])

    def test_blind_inputs(self):
        job = self.jobs["P16", "B"]
        atoms = [{"id": "U9", "text": "an atom"}]
        pkt = judge.support_input(job, atoms, ["S1.2"])
        self.assertEqual(set(pkt), {"atoms", "evidence", "question"})
        self.assertEqual(pkt["atoms"], {"U1": "an atom"})
        self.assertEqual(pkt["evidence"][0]["lines"], [[1, judge.evidence_map(job)["S1.2"][-1]]])
        with self.assertRaises(ValueError):
            judge.support_input(job, atoms, ["S9.99"])
        truth = judge.truth_input({**job, "atoms": atoms})
        self.assertEqual(set(truth), {"atoms", "question", "reference"})
        self.assertEqual(set(truth["reference"]), {"sources", "constraints", "boundary", "facts"})

    def test_invalid_evidence(self):
        atoms = [{"id": "U7"}]

        def vote(ids, label="supported"):
            return judge.decode_support({"checks": [["U1", label, ids, "reason"]]}, atoms, ["S1.9"])

        self.assertEqual(vote([1])["U7"]["refs"], ["S1.9"])
        for x in ([0], [True], [2], [], [1, 1]):
            with self.assertRaises(ValueError):
                vote(x)
        with self.assertRaises(ValueError):
            vote([1], "other")

    def test_truth_unknown_mapping(self):
        data = {"checks": [["U1", "unknown", "范围不足"]], "coverage": [["F1", ["U2"], "错误映射"]]}
        p = {"atoms": {"U1": "a"}, "reference": {"facts": {"F1": "b"}}}
        with self.assertRaises(ValueError):
            judge.decode_truth(data, p)
        data["coverage"][0][1] = []
        self.assertFalse(judge.decode_truth(data, p)[1]["F1"]["covered"])

    def test_subset_sizes(self):
        for n in range(1, 5):
            sets = judge.citation_sets({"citations": [{"ref": str(i)} for i in range(n)]})
            self.assertEqual(len(set(sets)), 2**n - 1)
        with self.assertRaises(ValueError):
            judge.citation_sets({"citations": [{"ref": "a"}] * 2})
        self.assertEqual(judge.citation_sets({"citations": []}), [()])

    def test_minimal_sets(self):
        def links(valid):
            opts = judge.citation_sets({"citations": [{"ref": r} for r in "abc"]})
            votes = {
                t: {"U1": {"label": "supported" if "".join(t) in valid else "partial"}} for t in opts
            }
            edges, flags = judge.link_votes(1, [{"id": "U1"}], votes)
            return {e["ref"] for e in edges if e["useful"]}, bool(flags)

        self.assertEqual(links({"ab", "abc"}), ({"a", "b"}, False))
        self.assertEqual(links({"a", "b", "ab", "bc", "ac", "abc"}), ({"a", "b"}, False))
        self.assertEqual(links({"a"}), ({"a"}, True))
        self.assertEqual(links(set()), (set(), False))

    def test_audit_no_borrowing(self):
        job = self.jobs["P02", "B"]
        leak = job["answer"]["claims"][1]["citations"][0]["ref"]
        with self.assertRaisesRegex(ValueError, "Leak between claims"):
            audit(
                job,
                {
                    "answer": job["answer"],
                    "atoms": [{"claim": 1, "context": {"refs": []}, "citation": {"refs": [leak]}}],
                },
            )

    def test_audit_cannot_rewrite_semantic_votes(self):
        job = self.jobs["P06", "B"]
        fact = {"id": "P06.F1", "grounded": True, "atoms": ["U1"]}
        row = {
            "answer": job["answer"],
            "flags": [],
            "facts": [fact],
            "counts": {"facts": 1, "unknown": 0},
            "links": [],
            "metrics": {},
            "atoms": [{"id": "U1", "claim": 1, "context": {"refs": []}, "citation": {"refs": ["S1.6"]}}],
        }
        result = audit(job, row)
        self.assertTrue(result["facts"][0]["grounded"])
        self.assertEqual(result["metrics"]["corroborated_coverage"], 0)
        self.assertTrue(result["flags"])
