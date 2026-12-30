"""Offline evaluation of four frozen query-routing variants over one shared judgment set."""

import argparse
import csv
from collections import defaultdict
from math import fsum, isclose
from pathlib import Path
from statistics import fmean

from medlens.loading.base import DATA, checksum, encode, jsonl, read_json, require, sha

from .files import corpus, write
from .rank_eval import QRELS, csv_text, detail, judgments
from .rank_metrics import CUTOFFS, aggregate, evaluate, validate_ranking
from .rank_run import DEPTH, C, checked, inputs, signature
from .rank_run import OUT as BASELINE

OUT = DATA / "benchmark/cross_v2"
GROUPS = ("base", "A", "B", "C")
ZH = ("zh_bm25", "zh_dense")
EN = ("en_bm25", "en_dense")
STAGES = ("rrf", "rerank")


def baseline(english, labels):
    """Bind probes to missed English pairs, never to question IDs alone."""
    manifest = read_json(BASELINE / "manifest.json")
    config = BASELINE / "config.json"
    runs = BASELINE / "runs.jsonl"
    traces = BASELINE / "direct_ranks.csv"
    require(manifest["qrels"] == checksum(checked(QRELS)), "Changed baseline judgments")
    require(manifest["config"] == checksum(config), "Changed baseline config")
    require(read_json(config) == {**signature(), "run_sha256": checksum(runs)}, "Changed baseline")
    require(manifest["artifacts"][traces.name] == checksum(traces), "Changed baseline traces")
    with traces.open(encoding="utf-8-sig", newline="") as stream:
        probes = {
            (r["qid"], r["chunk_id"])
            for r in csv.DictReader(stream)
            if r["lang"] == "en" and r["step"] == "outside_routes"
        }
    previous = {r["id"]: r["runs"] for r in jsonl(runs)}
    missed = set()
    for q, scores in labels.items():
        seen = {h["id"] for route in ("bm25", "dense") for h in previous[q][route]}
        missed.update((q, c) for c in english.intersection(scores) - seen if scores[c] == 2)
    require(probes == missed and len(probes) == 22, "Original 22 English misses changed")
    return previous, probes


def validate_arm(arm, routes, docs, filters):
    """Check ranks, scores, route membership, metadata constraints and exact RRF tie breaks."""
    hits = arm["runs"]
    require(set(arm["queries"]) == set(routes), "Wrong route queries")
    require(set(hits) == set(routes + STAGES), "Wrong routes")
    ids = {name: validate_ranking(items, DEPTH) for name, items in hits.items()}
    ranks = defaultdict(list)
    for name in routes:
        for i, c in enumerate(ids[name], 1):
            require(c in docs, f"Unknown document {c}")
            require(all(docs[c].metadata.get(k) == v for k, v in filters.items()), f"Filter: {c}")
            ranks[c].append(i)
    scores = {c: fsum(1 / (C + r) for r in positions) for c, positions in ranks.items()}
    expected = sorted(ranks, key=lambda c: (-scores[c], min(ranks[c]), c))[:DEPTH]
    require(expected == ids["rrf"], "RRF order changed")
    for h in hits["rrf"]:
        require(isclose(scores[h["id"]], h["score"], abs_tol=1e-12), "RRF score changed")
    require(set(ids["rerank"]) == set(expected), "Rerank changed membership")
    return {"union": set(ranks), **{stage: ids[stage] for stage in STAGES}}


def validate_runs(rows, plans, previous, docs):
    indexed = {}
    require([r["id"] for r in rows] == list(plans), "Questions missing, duplicated or out of order")
    for row in rows:
        q, arms = row["id"], row["arms"]
        plan = plans[q]
        require(row["text"] == plan.original_query and row["filters"] == plan.filters, q)
        require(set(arms) == set(GROUPS), f"{q} group mismatch")
        require(
            arms["base"]["queries"] == {"zh_bm25": plan.sparse_query, "zh_dense": plan.dense_query},
            f"{q} base query changed",
        )
        for m in ZH + STAGES:
            require(arms["base"]["runs"][m] == previous[q][m.removeprefix("zh_")], (q, m, "base"))
        for group in GROUPS:
            routes = ZH if group in ("base", "A") else ZH + EN
            indexed[q, group] = validate_arm(arms[group], routes, docs, row["filters"])
    return indexed


def augment(labels, notes, additions, expected, docs):
    """Only new, previously unjudged pairs may enter the supplement."""
    pending = expected - notes.keys()
    seen = set()
    for r in additions:
        q, c, grade = r["query_id"], r["chunk_id"], r["score"]
        key = q, c
        require(key in pending and key not in seen, (key, "Unexpected or duplicate label"))
        require(type(grade) is int and grade in (0, 1, 2), (key, "Bad grade"))
        require(isinstance(r["reason"], str) and r["reason"].strip(), (key, "Missing reason"))
        quote = r["quote"]
        require(isinstance(quote, str) and (not grade or quote.strip()), (key, "Missing quote"))
        require(quote in docs[c].page_content, (key, "Bad quote"))
        seen.add(key)
    require(pending == seen, f"Unjudged results: {sorted(pending - seen)[:5]}")
    for r in additions:
        q, c = r["query_id"], r["chunk_id"]
        labels[q][c] = r["score"]
        notes[q, c] = r


def measure(stages, labels, english, probes):
    """The unordered candidate union has coverage only, never MRR or nDCG."""
    direct = {c for c, score in labels.items() if score == 2}
    union = stages["union"]
    require(union <= labels.keys(), "Unjudged candidate")
    found = union & direct
    values = {
        "union": {
            "hit": int(bool(found)),
            "recall": len(found) / len(direct),
            "en": len(found & english),
            "found": len(found),
            "probe": len(found & probes),
        }
    }
    for stage in STAGES:
        ranked = stages[stage]
        values[stage] = {
            str(k): {
                **evaluate(ranked, labels, english, k),
                "probe": len(set(ranked[:k]) & probes),
            }
            for k in CUTOFFS
        }
    return values


def summarize(rows):
    union = [row["union"] for row in rows]
    summary = {
        "union": {
            "hit": fmean(m["hit"] for m in union),
            "recall": fmean(m["recall"] for m in union),
            **{name: sum(m[name] for m in union) for name in ("found", "en", "probe")},
        }
    }
    for stage in STAGES:
        summary[stage] = {}
        for k in map(str, CUTOFFS):
            group = [r[stage][k] for r in rows]
            summary[stage][k] = {**aggregate(group), "probe": sum(m["probe"] for m in group)}
    return summary


def metric_rows(group, metrics):
    yield {"group": group, "stage": "union", "k": "", **metrics["union"], "mrr": "", "ndcg": ""}
    for stage in STAGES:
        for k in CUTOFFS:
            yield {"group": group, "stage": stage, "k": k, **metrics[stage][str(k)]}


def probe_rows(probes, indexed):
    for q, c in sorted(probes):
        for group in GROUPS:
            rankings = indexed[q, group]
            row = {"qid": q, "chunk_id": c, "group": group, "union": int(c in rankings["union"])}
            for stage in STAGES:
                items = rankings[stage]
                row[stage] = items.index(c) + 1 if c in items else ""
            yield row


def analyze():
    require(read_json(OUT / "config.json")["run_sha256"] == checksum(OUT / "runs.jsonl"), "Run drift")
    plans = dict(inputs())
    docs = corpus()
    english = {c for c, doc in docs.items() if doc.metadata["language"] == "en"}
    grades, notes = judgments(plans, docs)
    previous, probes = baseline(english, grades)
    rows = list(jsonl(OUT / "runs.jsonl"))
    indexed = validate_runs(rows, plans, previous, docs)
    pairs = {(q, c) for (q, _), ranks in indexed.items() for c in ranks["union"]}
    additions = list(jsonl(OUT / "additions.jsonl"))
    augment(grades, notes, additions, pairs, docs)

    table, grouped = [], defaultdict(list)
    positives = {(q, c) for (q, c), record in notes.items() if record["score"] == 2}
    for row in rows:
        q = row["id"]
        targets = {c for qid, c in probes if q == qid}
        visible = {c for qid, c in positives if qid == q}
        for group in GROUPS:
            rankings = indexed[q, group]
            visible.update(rankings["union"])
            metrics = measure(rankings, grades[q], english, targets)
            row["arms"][group]["metrics"] = metrics
            grouped[group].append(metrics)
            for r in metric_rows(group, metrics):
                n = len(rankings[r["stage"]])
                table.append({"qid": q, **r, "returned": min(n, r["k"] or n)})
        row["docs"] = {
            c: {**detail(docs[c], notes[q, c]), "probe": (q, c) in probes} for c in sorted(visible)
        }
    summary = {group: summarize(grouped[group]) for group in GROUPS}
    totals = {
        "judged": len(notes),
        "direct": len(positives),
        "en": sum(c in english for q, c in positives),
        "added": len(additions),
    }
    stats = {"groups": GROUPS, "summary": summary, "totals": totals}
    files = {
        "summary.json": encode(stats) + "\n",
        "metrics.csv": csv_text([r for group in GROUPS for r in metric_rows(group, summary[group])]),
        "per_query.csv": csv_text(table),
        "probes.csv": csv_text(list(probe_rows(probes, indexed))),
        "dev-expanded.tsv": "query-id\tcorpus-id\tscore\n"
        + "".join(f"{q}\t{c}\t{grades[q][c]}\n" for q, c in sorted(notes)),
    }
    return {**stats, "queries": rows}, files


def publish(check=False):
    data, files = analyze()
    template = Path(__file__).with_name("cross_view.html").read_text(encoding="utf-8-sig")
    marker = "__CROSS_DATA__"
    require(template.count(marker) == 1, "Missing template marker")
    files["index.html"] = template.replace(marker, encode(data).replace("<", r"\u003c"))
    manifest = {
        "source_qrels": checksum(checked(QRELS)),
        "inputs": {p: checksum(OUT / p) for p in ("runs.jsonl", "additions.jsonl", "config.json")},
        "artifacts": {p: sha(text.encode()) for p, text in files.items()},
    }
    files["manifest.json"] = encode(manifest) + "\n"
    for name, text in files.items():
        if check:
            require((OUT / name).read_bytes() == text.encode(), f"File drift: {name}")
        else:
            write(OUT / name, text)
    print(data["totals"])
    for group, result in data["summary"].items():
        print(group, "union", result["union"], "rerank@5", result["rerank"]["5"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    publish(parser.parse_args().check)
