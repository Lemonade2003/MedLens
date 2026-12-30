"""Synthetic release50 contract tests. No model, remote request or benchmark data required."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from medlens.benchmark import release50_score as api


class ScoreRelease(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "qrels").mkdir()
        self.run_file = self.root / "run.jsonl"
        self.tsv = self.root / "qrels/test.tsv"
        self.qrels = "query-id\tcorpus-id\tscore\nA\ta\t2\nA\tb\t1\nA\tc\t0\nB\td\t2\n"
        self.tsv.write_text(self.qrels, encoding="utf-8-sig")
        self.write_jsonl(
            self.root / "queries.jsonl", [{"_id": q, "text": q + "?"} for q in ("A", "B", "DEV")]
        )
        docs = {
            c: SimpleNamespace(metadata={"language": "en" if c == "a" else "zh"}) for c in "abcdefghijkl"
        }
        mock = patch.object(api, "corpus", return_value=docs)
        mock.start()
        self.addCleanup(mock.stop)

    @staticmethod
    def write_jsonl(path, rows):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8-sig")

    def evaluate(self, *rows):
        self.write_jsonl(self.run_file, [{"id": q, "ids": ids} for q, ids in rows])
        return api.score("test", self.run_file, root=self.root)

    def test_short_and_empty_lists(self):
        report = self.evaluate(("B", []), ("A", ["b", "c", "a"]))
        self.assertEqual(report["questions"], 2)
        metrics = report["metrics"]
        self.assertEqual(list(metrics), [1, 3, 5, 10])
        self.assertEqual(metrics[1]["hit"], 0)
        self.assertEqual(metrics[1]["ndcg"], 0.25)
        self.assertAlmostEqual(metrics[3]["mrr"], 1 / 6)
        self.assertEqual(metrics[5]["hit"], 0.5)
        self.assertEqual(metrics[5]["recall"], 0.5)
        self.assertEqual(metrics[10]["found"], 1)
        self.assertEqual(metrics[10]["en"], 1)

    def test_unjudged_pairs_listed_before_scoring(self):
        with patch.object(api, "evaluate") as scorer, self.assertRaises(ValueError) as err:
            self.evaluate(("A", ["a", "d"]), ("B", ["a", "b"]))
        scorer.assert_not_called()
        for item in ("3 对", "补标", "A\td", "B\ta", "B\tb"):
            self.assertIn(item, str(err.exception))

    def test_invalid_rankings(self):
        for invalid in (None, "a", [False], [["a"]], [" "], ["xyz"], ["a", "a"], list("abcdefghijk")):
            with self.subTest(ids=invalid), self.assertRaises(ValueError):
                self.evaluate(("A", invalid), ("B", []))
        for invalid in (("DEV", []), ("A", []), ("", [])):
            with self.subTest(query=invalid), self.assertRaises(ValueError):
                self.evaluate(("A", []), invalid, ("B", []))
        with self.assertRaisesRegex(ValueError, "Missing queries: B"):
            self.evaluate(("A", []))

    def test_bad_labels(self):
        for extra in ("A\ta\t2", "C\tb\t0", "B\ta\t3", "B\tx\t0", "B\ta"):
            self.tsv.write_text(self.qrels + extra, encoding="utf-8")
            with self.subTest(label=extra), self.assertRaises(ValueError):
                self.evaluate(("A", []), ("B", []))

    def test_cli_output(self):
        result = self.evaluate(("A", ["a"]), ("B", ["d"]))
        capture = io.StringIO()
        with patch.object(api, "score", return_value=result) as scoring, redirect_stdout(capture):
            api.main(["--run", str(self.run_file), "--split", "test"])
        scoring.assert_called_once_with("test", self.run_file)
        self.assertEqual(json.loads(capture.getvalue())["metrics"]["10"]["hit"], 1.0)
