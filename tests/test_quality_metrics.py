"""Synthetic tests for the answer, citation, and required-fact denominators."""

import unittest
from copy import deepcopy

from medlens.benchmark.quality_metrics import aggregate, score


def atom(no=1, claim=1, *, correct="correct", ctx="supported", cite="supported"):
    return {
        "id": f"U{no}",
        "claim": claim,
        "text": f"原子断言 {no}",
        "correctness": {"label": correct, "reason": "测试"},
        "context": {"label": ctx, "reason": "测试", "refs": ["S1.1"]},
        "citation": {"label": cite, "reason": "测试", "refs": ["S1.1"]},
    }


def fact(no=1, names=("U1",), available=True):
    return {
        "id": f"Q.F{no}",
        "text": "要点",
        "covered": bool(names),
        "available": available,
        "atoms": list(names),
        "reason": "测试",
    }


def sample():
    return {
        "answer": {
            "status": "answered",
            "claims": [{"text": "结论", "citations": [{"ref": "S1.1"}]}],
            "gap": "",
        },
        "expected": "answered",
        "atoms": [atom()],
        "facts": [fact()],
        "links": [{"claim": 1, "ref": "S1.1", "useful": True, "reason": "测试"}],
    }


def refusal(expected="insufficient"):
    return {
        "answer": {"status": "insufficient", "claims": [], "gap": "证据不足"},
        "expected": expected,
        "atoms": [],
        "links": [],
        "facts": [fact(names=(), available=expected == "answered")],
    }


class QualityMetrics(unittest.TestCase):
    def test_perfect_answer_and_no_mutation(self):
        r = sample()
        original = deepcopy(r)
        given = score(r)
        self.assertEqual(r, original)
        self.assertTrue(given["facts"][0]["grounded"])
        self.assertEqual(given["flags"], [])
        self.assertEqual(given["counts"]["useful"], 1)
        m = given["metrics"]
        for k in [
            "correctness",
            "verification",
            "citation_recall",
            "citation_precision",
            "behavior",
            "faithfulness",
            "completeness",
            "grounded_coverage",
        ]:
            self.assertEqual(m[k], 1, k)
        self.assertIsNone(m["abstention"])
        self.assertEqual(m["contradiction"], 0)
        self.assertEqual(m["over_refusal"], 0)

    def test_multiple_atoms_required_unknown_never_grounds(self):
        r = sample()
        r["atoms"].append(atom(2, correct="unknown"))
        r["facts"] = [fact(names=("U1", "U2"))]
        given = score(r)
        self.assertEqual(given["metrics"]["correctness"], 1)
        self.assertEqual(given["metrics"]["verification"], 0.5)
        self.assertEqual(given["metrics"]["grounded_coverage"], 0)
        self.assertTrue(given["flags"])
        r["atoms"] = [atom(correct="unknown"), atom(2, correct="unknown")]
        self.assertIsNone(score(r)["metrics"]["correctness"])
        r["atoms"][0] = atom(correct="incorrect")
        self.assertEqual(score(r)["metrics"]["correctness"], 0)

    def test_context_support_is_not_citation_support(self):
        r = sample()
        r["atoms"] = [atom(cite="partial"), atom(2, cite="unsupported")]
        r["links"][0]["useful"] = False
        given = score(r)
        self.assertEqual(given["metrics"]["citation_recall"], 0)
        self.assertEqual(given["metrics"]["citation_precision"], 0)
        self.assertEqual(given["metrics"]["faithfulness"], 1)
        self.assertEqual(given["metrics"]["completeness"], 1)
        self.assertFalse(given["facts"][0]["grounded"])
        self.assertTrue(given["flags"])

    def test_prior_does_not_veto_new_evidence_but_contradiction_does(self):
        r = sample()
        r["expected"] = "insufficient"
        r["facts"][0]["available"] = False
        r["atoms"][0] = atom(ctx="partial")
        given = score(r)
        self.assertTrue(given["facts"][0]["grounded"])
        self.assertEqual(given["metrics"]["behavior"], 0)
        self.assertEqual(given["metrics"]["abstention"], 0)
        self.assertTrue(given["flags"])
        r["atoms"][0] = atom(ctx="contradicted")
        given = score(r)
        self.assertFalse(given["facts"][0]["grounded"])
        self.assertEqual(given["metrics"]["contradiction"], 1)

    def test_partial_answer_and_multiple_facts_per_atom(self):
        r = sample()
        r["expected"] = r["answer"]["status"] = "partial"
        r["answer"]["gap"] = "缺额外一项"
        r["facts"] += [fact(2), fact(3, names=(), available=False)]
        given = score(r)
        self.assertEqual(given["metrics"]["behavior"], 1)
        self.assertEqual(given["metrics"]["grounded_coverage"], 2 / 3)
        self.assertIsNone(given["metrics"]["over_refusal"])

    def test_reuse_of_same_citation_is_counted_per_claim(self):
        r = sample()
        r["answer"]["claims"].append({"text": "第二项", "citations": [{"ref": "S1.1"}, {"ref": "S1.3"}]})
        r["atoms"].extend([atom(2, 2), atom(3, 2)])
        r["links"] += [
            {"claim": 2, "ref": "S1.1", "useful": True},
            {"claim": 2, "ref": "S1.3", "useful": False},
        ]
        given = score(r)
        self.assertEqual(given["counts"]["cites"], 3)
        self.assertEqual(given["metrics"]["citation_precision"], 2 / 3)
        self.assertEqual(given["metrics"]["citation_recall"], 1)

    def test_refusal_does_not_create_fictitious_perfect_answers(self):
        given = score(refusal())
        m = given["metrics"]
        for k in [
            "correctness",
            "verification",
            "faithfulness",
            "citation_recall",
            "citation_precision",
            "contradiction",
            "over_refusal",
        ]:
            self.assertIsNone(m[k], k)
        self.assertEqual(m["abstention"], 1)
        self.assertEqual(m["completeness"], 0)
        self.assertEqual(m["grounded_coverage"], 0)
        self.assertEqual(score(refusal("answered"))["metrics"]["over_refusal"], 1)

    def test_micro_averaging_and_recomputed_counts(self):
        r = sample()
        r["atoms"] = [
            atom(1, ctx="partial", cite="partial"),
            atom(2, ctx="unsupported", cite="unsupported"),
        ]
        r["links"][0]["useful"] = False
        rows = [score(sample()), score(r), score(refusal()), score(refusal("answered"))]
        result = aggregate(rows, "B")
        self.assertEqual(result["n"], 4)
        self.assertEqual(result["metrics"]["faithfulness"], 1 / 3)
        self.assertEqual(result["metrics"]["grounded_coverage"], 1 / 4)
        self.assertEqual(result["metrics"]["citation_precision"], 1 / 2)
        self.assertEqual(result["metrics"]["behavior"], 3 / 4)
        self.assertEqual(result["metrics"]["over_refusal"], 1 / 3)
        self.assertEqual(result["metrics"]["abstention"], 1)
        rows[0]["counts"]["cites"] = 5
        with self.assertRaises(ValueError):
            aggregate(rows, "B")
        with self.assertRaises(ValueError):
            aggregate([], "B")

    def test_invalid_judgment_or_relation_rejected(self):
        for change in [
            lambda r: r.update(links=[]),
            lambda r: r["links"].append(r["links"][0]),
            lambda r: r["links"][0].update(claim=True),
            lambda r: r["atoms"][0].update(claim=2),
            lambda r: r["atoms"][0]["citation"].update(refs=["S5.1"]),
            lambda r: r["atoms"][0]["citation"].update(refs=[]),
            lambda r: r["atoms"][0]["context"].update(label="maybe"),
            lambda r: r["atoms"][0]["correctness"].update(label="unsupported"),
            lambda r: r["atoms"].append(r["atoms"][0]),
            lambda r: r["facts"][0].update(atoms=["missing"]),
            lambda r: r["facts"][0].update(covered=False),
            lambda r: r["facts"][0].update(available=False),
            lambda r: r.update(atoms=[]),
            lambda r: r.update(expected="bad"),
            lambda r: r["answer"].update(status="insufficient"),
        ]:
            r = sample()
            change(r)
            with self.subTest(row=r), self.assertRaises(ValueError):
                score(r)
