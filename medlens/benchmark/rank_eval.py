"""Score local rankings only after retrieval. Generate offline reports or verify every artifact."""

import argparse
import csv
from collections import defaultdict
from io import StringIO
from pathlib import Path
from statistics import median

from langchain_core.documents import Document

from medlens.loading.base import checksum, encode, jsonl, read_json, require, sha
from medlens.retrieval.fusion import fuse

from .files import corpus, write
from .rank_metrics import CUTOFFS, aggregate, evaluate, validate_ranking
from .rank_run import DEPTH, METHODS, OUT, C, checked, inputs, signature

QRELS = "beir/qrels/dev-reviewed.tsv"


def judgments(queries, docs):
    details = list(jsonl(checked("reviewed.jsonl")))
    info = {(r["query_id"], r["chunk_id"]): r for r in details}
    grades = defaultdict(dict)
    with checked(QRELS).open(encoding="utf-8-sig", newline="") as f:
        rows = csv.reader(f, delimiter="\t")
        require(next(rows) == ["query-id", "corpus-id", "score"], "Qrels header")
        for q, c, g in rows:
            require(q in queries and c in docs and c not in grades[q], (q, c))
            require(g in ("0", "1", "2") and info[q, c]["score"] == int(g), "Label mismatch")
            grades[q][c] = int(g)
    require(len(info) == len(details) == sum(map(len, grades.values())) == 877, "Wrong qrels snapshot")
    return grades, info


def verify_routes(runs, plans, docs):
    """Check product rankings against the independent pool log, never fill in missing ranks."""
    frozen = defaultdict(list)
    for r in jsonl(checked("control.jsonl")):
        for source, m in (("opt_bm25", "bm25"), ("opt_faiss", "dense")):
            rank = r["provenance"].get(source)
            if rank and rank <= DEPTH:
                frozen[r["query_id"], m].append((rank, r["chunk_id"]))
    for row in runs:
        q = row["id"]
        require(row["runs"].keys() == set(METHODS), "Unexpected method")
        ids = {m: validate_ranking(h, DEPTH) for m, h in row["runs"].items()}
        for m in ("bm25", "dense"):
            require(sorted(frozen[q, m]) == list(enumerate(ids[m], 1)), f"Route drift {q} {m}")
            for c in ids[m]:
                require(all(docs[c].metadata.get(k) == v for k, v in plans[q].filters.items()), "Filter")
        hits = {
            r: [Document(id=c, page_content="") for c in ids[m]]
            for r, m in (("bm25", "bm25"), ("faiss", "dense"))
        }
        expected = fuse(hits, k=DEPTH, c=C)
        require(ids["rrf"] == [d.id for d in expected], "RRF drift")
        require(
            all(
                h["score"] == d.metadata["rrf"]["score"]
                for d, h in zip(expected, row["runs"]["rrf"], strict=True)
            ),
            "RRF score mismatch",
        )
        require(set(ids["rrf"]) == set(ids["rerank"]), "Rerank changed candidate membership")


def csv_text(records):
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return "\ufeff" + stream.getvalue()


def detail(d, judgment):
    return {
        "title": d.metadata["title"],
        "source": d.metadata["organization"],
        "language": d.metadata["language"],
        "text": d.page_content,
        "grade": judgment["score"],
        "reason": judgment["reason"],
        "quote": judgment["quote"],
    }


def analyze():
    config = read_json(OUT / "config.json")
    require(config == {**signature(), "run_sha256": checksum(OUT / "runs.jsonl")}, "Run drift")
    plans = dict(inputs())
    docs = corpus()
    runs = list(jsonl(OUT / "runs.jsonl"))
    require([r["id"] for r in runs] == list(plans), "Query mismatch")
    verify_routes(runs, plans, docs)
    grades, notes = judgments(plans, docs)
    english = {d.id for d in docs.values() if d.metadata["language"] == "en"}
    with checked("probes.csv").open(encoding="utf-8-sig", newline="") as f:
        probes = {(p["qid"], p["chunk_id"]) for p in csv.DictReader(f)}
    require(
        len(probes) == 15 and all(grades[q][c] == 2 and c in english for q, c in probes), "Probe drift"
    )
    queries, table, traces = [], [], []
    union_size = 0
    for row in runs:
        q, rankings = row["id"], row["runs"]
        labels, plan = grades[q], plans[q]
        ids = {m: [h["id"] for h in rankings[m]] for m in METHODS}
        union = set(ids["bm25"] + ids["dense"])
        union_size += len(union)
        positives = {c for c, g in labels.items() if g == 2}
        metrics = {}
        for k in CUTOFFS:
            values = {m: evaluate(ids[m], labels, english, k) for m in METHODS}
            metrics[str(k)] = values
            for m, scores in values.items():
                table.append(
                    {
                        "qid": q,
                        "k": k,
                        "method": m,
                        **scores,
                        "direct": len(positives),
                        "returned": len(ids[m][:k]),
                    }
                )
        for c in sorted(positives):
            ranks = {m: ids[m].index(c) + 1 if c in ids[m] else "" for m in METHODS}
            if c not in union:
                step = "outside_routes"
            elif not ranks["rrf"]:
                step = "rrf_cut"
            elif ranks["rerank"] > 5:
                step = "rerank_below_5"
            else:
                step = "top5"
            traces.append(
                {
                    "qid": q,
                    "chunk_id": c,
                    "lang": docs[c].metadata["language"],
                    "old_probe": int((q, c) in probes),
                    **ranks,
                    "step": step,
                }
            )
        queries.append(
            {
                "id": q,
                "text": plan.original_query,
                "sparse": plan.sparse_query,
                "dense": plan.dense_query,
                "filters": plan.filters,
                "metrics": metrics,
                "runs": rankings,
                "docs": {c: detail(docs[c], notes[q, c]) for c in sorted(union | positives)},
            }
        )

    summary = {
        str(k): {m: aggregate([q["metrics"][str(k)][m] for q in queries]) for m in METHODS}
        for k in CUTOFFS
    }
    overview = [{"k": k, "method": m, **summary[str(k)][m]} for k in CUTOFFS for m in METHODS]
    diagnostic = {
        "qrels": len(notes),
        "direct": len(traces),
        "english": sum(r["lang"] == "en" for r in traces),
        "union": union_size,
        "unjudged": 0,
        "median_ms_after_first": {
            name: median(r["seconds"][name] for r in runs[1:]) * 1000
            for name in ("routes", "fusion", "rerank")
        },
        "query_count": len(queries),
        "by_stage": {
            step: {
                "all": sum(t["step"] == step for t in traces),
                "en": sum(t["step"] == step and t["lang"] == "en" for t in traces),
            }
            for step in ("outside_routes", "rrf_cut", "rerank_below_5", "top5")
        },
    }
    data = {"methods": METHODS, "summary": summary, "queries": queries, "diagnostic": diagnostic}
    return (
        data,
        diagnostic,
        {
            "metrics.csv": csv_text(overview),
            "per_query.csv": csv_text(table),
            "direct_ranks.csv": csv_text(traces),
        },
    )


def publish(check=False):
    data, diagnostic, files = analyze()
    template = Path(__file__).with_name("rank_view.html").read_text(encoding="utf-8-sig")
    require(template.count("__RANK_DATA__") == 1, "Missing template marker")
    files["index.html"] = template.replace("__RANK_DATA__", encode(data).replace("<", r"\u003c"))
    files["summary.json"] = encode({"summary": data["summary"], "diagnostic": diagnostic}) + "\n"
    manifest = {
        "qrels": checksum(checked(QRELS)),
        "config": checksum(OUT / "config.json"),
        "artifacts": {name: sha(text.encode()) for name, text in files.items()},
    }
    files["manifest.json"] = encode(manifest) + "\n"
    for name, text in files.items():
        if check:
            require((OUT / name).read_bytes() == text.encode(), f"File drift: {name}")
        else:
            write(OUT / name, text)
    print(files["metrics.csv"])
    print(diagnostic)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    publish(parser.parse_args().check)
