"""Require an independent vote for every passage and record all adjudications."""

import argparse
from collections import Counter

from medlens.loading.base import jsonl, read_json, require

from .files import rows
from .judging import _quote
from .release50_label import FIRST, review_inputs
from .release50_run import ROOT

REVIEW = ROOT / "review"
DECISIONS = ROOT / "decisions.json"
LABELS = ROOT / "annotations.jsonl"


def checked_vote(vote, body):
    grade, why, fragment = vote
    require(type(grade) is int and grade in (0, 1, 2) and why.strip(), "Invalid vote")
    quote = _quote(fragment, body)
    require(bool(grade) == bool(fragment) == bool(quote), "Bad excerpt: " + fragment)
    return grade, why, quote


def combine(*, inspection=False):
    data = review_inputs()
    first = list(jsonl(FIRST))
    votes = {(r["query_id"], r["no"]): r for r in first}
    require(len(votes) == len(first) == sum(len(q["passages"]) for q in data), "Missing primary")
    decisions = read_json(DECISIONS) if DECISIONS.exists() else {}
    labels, disputes, keys = [], [], set()
    for q in data:
        qid = q["id"]
        second = read_json(REVIEW / (qid + ".json"))
        require(second["id"] == qid and second["count"] == len(q["passages"]), qid)
        require(set(second["votes"]) <= {str(p["no"]) for p in q["passages"]}, "Bad review ID")
        for p in q["passages"]:
            i = p["no"]
            k = f"{qid}/{i}"
            keys.add(k)
            primary = votes[qid, i]
            raw = second["votes"].get(str(i), [0, "没有支持所问的关系或条件。", ""])
            try:
                grade, reason, quote = checked_vote(raw, p["text"])
            except ValueError:
                if not inspection and k not in decisions:
                    raise
                grade, reason, quote = raw[0], raw[1], ""
            mismatch = primary["score"] != grade or primary["quote_review"] or (grade and not quote)
            if mismatch:
                disputes.append(
                    {
                        "key": k,
                        "question": q["question"],
                        "criteria": q["criteria"],
                        "qwen": [primary["score"], primary["reason"], primary["quote"]],
                        "review": raw,
                        **p,
                    }
                )
            if k in decisions:
                grade, reason, quote = checked_vote(decisions[k], p["text"])
            labels.append(
                {
                    "query_id": qid,
                    "chunk_id": primary["chunk_id"],
                    "score": grade,
                    "quote": quote,
                    "reason": reason,
                    "qwen": primary["score"],
                    "review": raw[0],
                    "adjudicated": k in decisions,
                    "no": i,
                }
            )
    missing = {d["key"] for d in disputes} - decisions.keys()
    require(decisions.keys() <= keys, "Unknown adjudication key")
    if inspection:
        rows(ROOT / "work" / "disputes.jsonl", disputes)
        print("Disputes", len(disputes), "outstanding", len(missing))
    else:
        require(not missing, f"Missing decisions: {sorted(missing)}")
    return labels


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["inspect", "merge"])
    opts = cli.parse_args()
    require(not (ROOT / "manifest.json").exists(), "Keep published run")
    result = combine(inspection=opts.stage == "inspect")
    if opts.stage == "merge":
        rows(LABELS, result)
    print(Counter(r["score"] for r in result))
