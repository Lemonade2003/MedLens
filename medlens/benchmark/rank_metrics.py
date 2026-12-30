"""Graded retrieval metrics. Only grade 2 can satisfy an entire question by itself."""

from math import isfinite, log2
from statistics import fmean

from medlens.loading.base import require

CUTOFFS = (1, 3, 5, 10)
MACRO = ("hit", "recall", "mrr", "ndcg")


def dcg(grades):
    """Linear gains, with the first result discounted by log2(2)."""
    return sum(g / log2(rank + 1) for rank, g in enumerate(grades, 1))


def evaluate(ranking, labels, english, k):
    """Measure the given prefix against all judgments for one question."""
    require(type(k) is int and k > 0, "Invalid cutoff")
    require(len(set(ranking)) == len(ranking), "Repeated ID")
    require(set(ranking) <= labels.keys(), "Unjudged retrieval result")
    require(all(type(g) is int and g in (0, 1, 2) for g in labels.values()), "Invalid grade")
    available = sum(g == 2 for g in labels.values())
    require(available > 0, "This pilot requires a direct answer for every query")
    prefix = ranking[:k]
    direct = [rank for rank, cid in enumerate(prefix, 1) if labels[cid] == 2]
    ideal = dcg(sorted(labels.values(), reverse=True)[:k])
    return {
        "hit": int(bool(direct)),
        "recall": len(direct) / available,
        "mrr": 1 / direct[0] if direct else 0.0,
        "ndcg": dcg(labels[c] for c in prefix) / ideal,
        "found": len(direct),
        "en": sum(cid in english and labels[cid] == 2 for cid in prefix),
    }


def aggregate(group):
    """Query macro means for rates; raw totals for diagnostic counts."""
    require(group, "No questions")
    return {m: fmean(x[m] for x in group) for m in MACRO} | {
        m: sum(x[m] for x in group) for m in ("en", "found")
    }


def validate_ranking(hits, limit=10):
    require(len(hits) <= limit, "Too many hits")
    ids = [x["id"] for x in hits]
    require(len(set(ids)) == len(ids), "Repeated ID")
    values = [x["score"] for x in hits]
    require(all(isfinite(s) for s in values) and values == sorted(values, reverse=True), "Bad scores")
    return ids
