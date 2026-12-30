"""Offline release50 scoring. Run rows are {"id": "T01", "ids": ["chunk_id", ...]}."""

import argparse
import csv
import json
from pathlib import Path

from medlens.loading.base import DATA, jsonl, require

from .files import corpus
from .rank_metrics import CUTOFFS, aggregate, evaluate

BEIR = DATA / "benchmark/release50/beir"


def _identifier(value):
    return isinstance(value, str) and bool(value.strip()) and value == value.strip()


def _judgments(root, split, languages):
    require(split in ("dev", "test"), "Expected dev or test")
    questions = set()
    for row in jsonl(root / "queries.jsonl"):
        require(isinstance(row, dict) and _identifier(row.get("_id")), "Invalid query ID")
        q = row["_id"]
        require(q not in questions, f"Duplicate query ID: {q}")
        require(isinstance(row.get("text"), str) and row["text"].strip(), f"Empty question: {q}")
        questions.add(q)

    labels = {}
    with (root / "qrels" / f"{split}.tsv").open(encoding="utf-8-sig", newline="") as f:
        rows = csv.reader(f, delimiter="\t")
        require(next(rows, None) == ["query-id", "corpus-id", "score"], "Invalid qrels header")
        for n, row in enumerate(rows, 2):
            require(len(row) == 3, f"Malformed qrels row {n}")
            q, c, g = row
            require(q in questions and c in languages, f"Unknown qrels ID on row {n}: {q} / {c}")
            require(g in ("0", "1", "2"), f"Invalid grade on row {n}")
            judged = labels.setdefault(q, {})
            require(c not in judged, f"Duplicate judgment: {q} / {c}")
            judged[c] = int(g)
    require(labels, f"Empty {split} qrels")
    for q, entries in labels.items():
        require(2 in entries.values(), f"No direct evidence in qrels: {q}")
    return labels


def _rankings(path, labels, languages):
    rankings = {}
    missing = []
    for n, row in enumerate(jsonl(path), 1):
        require(isinstance(row, dict) and _identifier(row.get("id")), f"Invalid run row {n}")
        q = row["id"]
        require(q in labels, f"Query outside this split: {q}")
        require(q not in rankings, f"Repeated query: {q}")
        ids = row.get("ids")
        require(isinstance(ids, list) and len(ids) <= max(CUTOFFS), f"Expected 0 to 10 results: {q}")
        require(all(_identifier(c) and c in languages for c in ids), f"Invalid chunk ID: {q}")
        require(len(set(ids)) == len(ids), f"Repeated chunk ID: {q}")
        rankings[q] = ids
        missing.extend((q, c) for c in ids if c not in labels[q])
    absent = sorted(labels.keys() - rankings.keys())
    require(not absent, "Missing queries: " + ", ".join(absent))
    if missing:
        pairs = "\n".join(f"{q}\t{c}" for q, c in sorted(missing))
        raise ValueError(f"有 {len(missing)} 对尚未标注，请先补标再评分。\nquery-id\tcorpus-id\n{pairs}")
    return rankings


def score(split, run, *, root=BEIR):
    """Return a macro scorecard, treating an explicit empty ranking as a miss."""
    languages = {cid: d.metadata["language"] for cid, d in corpus().items()}
    labels = _judgments(root, split, languages)
    rankings = _rankings(Path(run), labels, languages)
    english = {cid for cid, language in languages.items() if language == "en"}
    metrics = {
        k: aggregate([evaluate(rankings[q], items, english, k) for q, items in labels.items()])
        for k in CUTOFFS
    }
    return {"split": split, "questions": len(labels), "metrics": metrics}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("dev", "test"))
    parser.add_argument("--run", required=True, type=Path, help="JSONL, one ranked list per query")
    args = parser.parse_args(argv)
    try:
        report = score(args.split, args.run)
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
