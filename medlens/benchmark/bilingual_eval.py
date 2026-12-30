"""Evaluate four paired rerankers without changing B's candidates, questions or qrels."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from medlens.loading.base import checksum, encode, jsonl, read_json, require, sha
from medlens.retrieval.bilingual_rerank import dual_score, orders

from .bilingual_run import CROSS, OUT, verified
from .files import corpus, write
from .rank_eval import csv_text, detail
from .rank_metrics import CUTOFFS, aggregate, evaluate
from .rank_run import checked

METHODS = ("zh", "en", "matched", "dual")
LANGS = ("zh", "en")


def evidence():
    manifest = read_json(CROSS / "manifest.json")
    path = CROSS / "dev-expanded.tsv"
    require(
        manifest["artifacts"][path.name] == checksum(path)
        and manifest["inputs"]["additions.jsonl"] == checksum(CROSS / "additions.jsonl"),
        "Changed judgments",
    )
    labels = defaultdict(dict)
    info = {
        (r["query_id"], r["chunk_id"]): r
        for src in (checked("reviewed.jsonl"), CROSS / "additions.jsonl")
        for r in jsonl(src)
    }
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        require(next(reader) == ["query-id", "corpus-id", "score"], "Qrels header")
        for q, c, g in reader:
            require(
                c not in labels[q] and g in {"0", "1", "2"} and info[q, c]["score"] == int(g), (q, c)
            )
            labels[q][c] = int(g)
    require(sum(map(len, labels.values())) == len(info) == 1015, "Wrong label count")
    return labels, info


def changes(docs, lang, method):
    """Concentrate on the same 2-point pairs present at the input of every arm."""
    items = [d for d in docs if d["grade"] == 2 and d["language"] == lang]
    old = [d["ranks"]["zh"] for d in items]
    new = [d["ranks"][method] for d in items]
    pairs = list(zip(old, new, strict=True))
    return {
        "n": len(items),
        "mean": fmean(new),
        "up": sum(y < x for x, y in pairs),
        "same": sum(y == x for x, y in pairs),
        "down": sum(y > x for x, y in pairs),
        "in5": sum(y <= 5 < x for x, y in pairs),
        "out5": sum(x <= 5 < y for x, y in pairs),
        "top5": sum(y <= 5 for y in new),
        "top1": sum(y == 1 for y in new),
    }


def analyze():
    items, scores = verified()
    require(read_json(OUT / "slates.json") == items, "Frozen slates changed")
    docs = corpus()
    english = {c for c, d in docs.items() if d.metadata["language"] == "en"}
    labels, info = evidence()
    require(set(labels) == {r["id"] for r in items}, "Qrels keys")
    queries, per_query, traces, runs = [], [], [], []
    for item, row in zip(items, scores, strict=True):
        q, ids = item["id"], item["ids"]
        languages = [docs[c].metadata["language"] for c in ids]
        rankings = orders(ids, languages, row["zh"], row["en"])
        for m in METHODS:
            require(Counter(rankings[m]) == Counter(ids), f"Candidate drift {q} {m}")
        require([docs[c].metadata["language"] for c in rankings["matched"]] == languages, "Slot drift")
        runs.append({"id": q, "rrf": ids, "runs": rankings})
        metrics = {}
        for k in CUTOFFS:
            values = {m: evaluate(rankings[m], labels[q], english, k) for m in METHODS}
            metrics[str(k)] = values
            for m, stats in values.items():
                per_query.append(
                    {
                        "qid": q,
                        "method": m,
                        "k": k,
                        **stats,
                        "total_direct": sum(g == 2 for g in labels[q].values()),
                        "first_direct": next(
                            (i for i, c in enumerate(rankings[m][:k], 1) if labels[q][c] == 2), ""
                        ),
                    }
                )
        candidates = []
        for i, c in enumerate(ids):
            ranks = {m: rankings[m].index(c) + 1 for m in METHODS}
            values = {
                "zh": row["zh"][i],
                "en": row["en"][i],
                "dual": dual_score(ranks["zh"], ranks["en"]),
            }
            doc = {
                "id": c,
                **detail(docs[c], info[q, c]),
                "rrf": i + 1,
                "ranks": ranks,
                "scores": values,
            }
            candidates.append(doc)
            traces.append(
                {
                    "qid": q,
                    "chunk_id": c,
                    "language": doc["language"],
                    "grade": doc["grade"],
                    "rrf": i + 1,
                    **{m + "_rank": ranks[m] for m in METHODS},
                    **{m + "_score": score for m, score in values.items()},
                    **{m + "_gain_vs_zh": ranks["zh"] - ranks[m] for m in METHODS[1:]},
                    "source": doc["source"],
                    "reason": doc["reason"],
                }
            )
        queries.append(
            {
                "id": q,
                "text": item["text"],
                "english": item["english"],
                "metrics": metrics,
                "docs": candidates,
            }
        )

    summary = {
        str(k): {m: aggregate([r["metrics"][str(k)][m] for r in queries]) for m in METHODS}
        for k in CUTOFFS
    }
    all_docs = [d for r in queries for d in r["docs"]]
    movement = {m: {l: changes(all_docs, l, m) for l in LANGS} for m in METHODS}
    totals = Counter(d["language"] for d in all_docs if d["grade"] == 2)
    require(totals == {"zh": 21, "en": 28}, "Unexpected pool")
    old = read_json(CROSS / "summary.json")["summary"]["B"]["rerank"]
    require(
        all(
            all(summary[k]["zh"][f] == v for f, v in stats.items() if f != "probe")
            for k, stats in old.items()
        ),
        "Chinese control no longer matches B",
    )
    require(
        len(
            {
                (summary["10"][m]["found"], summary["10"][m]["hit"], summary["10"][m]["recall"])
                for m in METHODS
            }
        )
        == 1,
        "Top 10 drift",
    )
    # The input order is a reference, outside the four treatments.
    # Removing P06 here only changes the averaging set, never a ranking.
    checks = []
    for k in CUTOFFS:
        for m in ("rrf", *METHODS):
            pairs = {
                r["id"]: (
                    evaluate(r["ids"], labels[r["id"]], english, k)
                    if m == "rrf"
                    else q["metrics"][str(k)][m]
                )
                for r, q in zip(items, queries, strict=True)
            }
            for excluded in ("", "P06"):
                part = [v for qid, v in pairs.items() if qid != excluded]
                checks.append(
                    {
                        "method": m,
                        "k": k,
                        "excluded": excluded,
                        "n": len(part),
                        **aggregate(part),
                    }
                )
    compact = {"methods": METHODS, "summary": summary, "language": movement, "checks": checks}
    tables = {
        "sensitivity.csv": csv_text(checks),
        "metrics.csv": csv_text(
            [{"method": m, "k": k, **summary[str(k)][m]} for k in CUTOFFS for m in METHODS]
        ),
        "per_query.csv": csv_text(per_query),
        "language.csv": csv_text(
            [{"method": m, "language": l, **movement[m][l]} for m in METHODS for l in LANGS]
        ),
        "candidates.csv": csv_text(traces),
        "direct_ranks.csv": csv_text([x for x in traces if x["grade"] == 2]),
        "p06.csv": csv_text([x for x in traces if x["qid"] == "P06"]),
        "runs.jsonl": "".join(encode(r) + "\n" for r in runs),
        "summary.json": encode(compact) + "\n",
    }
    return {**compact, "queries": queries}, tables


def publish(check=False):
    data, files = analyze()
    marker = "__BILINGUAL_DATA__"
    template = Path(__file__).with_name("bilingual_view.html").read_text(encoding="utf-8-sig")
    require(template.count(marker) == 1, "Template marker")
    files["index.html"] = template.replace(marker, encode(data).replace("<", r"\u003c"))
    report = {
        "source": checksum(CROSS / "runs.jsonl"),
        "qrels": checksum(CROSS / "dev-expanded.tsv"),
        "config": checksum(OUT / "config.json"),
        "slates": checksum(OUT / "slates.json"),
        "ranking": checksum(Path(orders.__code__.co_filename)),
        "artifacts": {k: sha(v.encode()) for k, v in files.items()},
    }
    files["manifest.json"] = encode(report) + "\n"
    for name, text in files.items():
        if check:
            require((OUT / name).read_bytes() == text.encode(), "Output changed " + name)
        else:
            write(OUT / name, text)
    print("Verified" if check else "Saved", len(data["queries"]), "questions; fixed B pool")
    for m in METHODS:
        print(m, data["summary"]["5"][m])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    publish(parser.parse_args().check)
