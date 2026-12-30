"""Disjoint test splits. Spotting a defective citation is the positive class."""

from collections import Counter, defaultdict
from random import Random
from statistics import fmean

from medlens.loading.base import require

from .judge_bench import ACTIVE, LABELS
from .quality_metrics import CORRECTNESS


def ratio(a, b):
    return a / b if b else None


def verdict(t, p):
    if t == "supported":
        return "tn" if p == "supported" else "fp"
    return "fn" if p == "supported" else "tp"


def binary(c):
    tp, fp, tn, fn = (c.get(k, 0) for k in ("tp", "fp", "tn", "fn"))
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "accuracy": ratio(tp + tn, tp + tn + fp + fn),
        "fpr": ratio(fp, fp + tn),
        "fnr": ratio(fn, fn + tp),
    }


def categories(pairs, labels):
    m = {t: {p: 0 for p in labels} for t in labels}
    for t, p in pairs:
        require(t in m and p in m[t], "Unexpected class")
        m[t][p] += 1
    cls = {}
    total = sum(sum(v.values()) for v in m.values())
    correct = sum(m[i][i] for i in labels)
    for t in labels:
        a, b = sum(m[t].values()), sum(m[j][t] for j in labels)
        n = m[t][t]
        cls[t] = {
            "n": a,
            "predicted": b,
            "hits": n,
            "precision": ratio(n, b),
            "recall": ratio(n, a),
            "f1": ratio(2 * n, a + b),
        }
    active = [s["f1"] for s in cls.values() if s["f1"] is not None]
    expected = sum(s["n"] * s["predicted"] for s in cls.values())
    return {
        "n": total,
        "hits": correct,
        "accuracy": ratio(correct, total),
        "matrix": m,
        "labels": list(labels),
        "classes": cls,
        "macro_f1": fmean(active) if active else None,
        "kappa": ratio(correct * total - expected, total * total - expected),
    }


def simple(rows, lookup):
    mat = categories([(r["expected"], r["predicted"]) for r in rows], LABELS)
    b = binary(Counter(verdict(r["expected"], r["predicted"]) for r in rows))
    errors = [r for r in rows if r["expected"] != "supported"]
    pairs = sum(
        lookup[r["base"]]["predicted"] == "supported" and r["predicted"] != "supported" for r in errors
    )
    return {
        **b,
        "n": mat["n"],
        "macro_f1": mat["macro_f1"],
        "four_hits": mat["hits"],
        "pairs": len(errors),
        "paired_successes": pairs,
        "paired_rate": ratio(pairs, len(errors)),
    }


def intervals(rows, lookup, rounds):
    """Resample whole question clusters including both anchors and all associated variants."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["qid"]].append(r)
    units = list(groups.values())
    rng = Random(20261230)
    samples = defaultdict(list)
    for _ in range(rounds):
        draw = [r for group in rng.choices(units, k=len(units)) for r in group]
        values = simple(draw, lookup)
        for k in ("f1", "precision", "recall", "macro_f1", "paired_rate", "fpr", "fnr"):
            if values[k] is not None:
                samples[k].append(values[k])
    result = {}
    for k, v in samples.items():
        v.sort()
        result[k] = {
            "lo": v[round(0.025 * (len(v) - 1))],
            "hi": v[round(0.975 * (len(v) - 1))],
            "valid": len(v),
        }
    return result


def summarize(raw, behavior, rounds=2000):
    scored = [r for r in raw if r["tier"] != "review"]
    lookup = {r["id"]: r for r in scored}
    require(len(lookup) == len(scored) and bool(scored), "No samples or duplicate")
    for r in scored:
        anchor = lookup[r["base"]]
        require(
            anchor["kind"] == "clean"
            and anchor["expected"] == "supported"
            and anchor["qid"] == r["qid"],
            "Bad control",
        )

    def stable(rows, kind):
        if kind == "replicate":
            labels = [r["repeats"] for r in rows]
        else:
            labels = [[lookup[r["base"]]["predicted"], r["predicted"]] for r in rows]
        hits = sum(len(set(x)) == 1 for x in labels)
        good = sum(set(x) == {r["expected"]} for r, x in zip(rows, labels, strict=True))
        return {"n": len(rows), "consistent": hits, "rate": ratio(hits, len(rows)), "all_correct": good}

    equal = ("paraphrase", "reorder", "english")
    check = [r for r in scored if r["truth"]]
    scenarios = [s for s in behavior if s["claims"]]
    signatures = {s["reference_call"]: s for s in scenarios}
    unique = list(signatures.values())

    def coverage(rows):
        return {
            "n": len(rows),
            "exact": sum(r["covered"] == r["predicted"] for r in rows),
            "present": sum(len(r["covered"]) for r in rows),
            "omitted": sum(r["n"] - len(r["covered"]) for r in rows),
            "correctly_absent": sum(r["n"] - len(set(r["covered"] + r["predicted"])) for r in rows),
            "hits": sum(r["hits"] for r in rows),
        }

    return {
        "questions": len({r["qid"] for r in raw}),
        "review": len(raw) - len(scored),
        "headline": simple(scored, lookup),
        "confusion": categories([(r["expected"], r["predicted"]) for r in scored], LABELS),
        "by_kind": {
            kind: simple([r for r in scored if r["kind"] == kind], lookup)
            for kind in sorted({r["kind"] for r in scored})
        },
        "truth": categories(
            [(r["truth"]["expected"], r["truth"]["predicted"]) for r in check], CORRECTNESS
        ),
        "invariance": {
            **{k: stable([r for r in scored if r["kind"] == k], k) for k in equal},
            "all": stable([r for r in scored if r["kind"] in equal], "all"),
            "repeat": stable([r for r in scored if r["repeats"]], "replicate"),
        },
        "behavior": {
            "n": len(behavior),
            "status_design": dict(Counter(r["expected"] for r in behavior)),
            "non_empty": len(scenarios),
            "matched_by_construction": sum(s["status_match"] for s in behavior),
            "unique_reference_tasks": coverage(unique),
        },
        "dev_cluster_bootstrap_95": intervals(scored, lookup, rounds) if rounds else None,
    }


def report(rows, behavior):
    require(all(r["split"] in ACTIVE for r in rows + behavior), "Holdout labels must stay offline")
    return {
        s: summarize(
            [r for r in rows if r["split"] == s],
            [b for b in behavior if b["split"] == s],
            2000 if s == "dev" else 0,
        )
        for s in ACTIVE
    }
