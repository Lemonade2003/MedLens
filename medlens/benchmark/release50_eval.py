"""Export a versioned benchmark, a browser report and reproducible runs for each split."""

import argparse
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from medlens.loading.base import DATA, checksum, encode, jsonl, read_json, require, sha
from medlens.retrieval.bilingual_rerank import orders
from medlens.retrieval.multilingual import fuse_multi

from .bilingual_eval import evidence
from .bilingual_run import CROSS, verified
from .files import corpus, write
from .rank_eval import csv_text, detail
from .rank_metrics import CUTOFFS, MACRO, aggregate, evaluate, validate_ranking
from .rank_run import DEPTH, C, checked, signature
from .release50_label import FIRST, PACKET, POOL
from .release50_merge import DECISIONS, LABELS, REVIEW, combine
from .release50_run import CARDS, PLANS, ROOT, SCORES, locked, questions

METHODS = ("bm25", "dense", "rrf", "zh", "en")
ROUTES = ("zh_bm25", "zh_dense", "en_bm25", "en_dense")


def lines(values):
    return "".join(encode(r) + "\n" for r in values)


def dev_data():
    _, scores = verified()
    grades, info = evidence()
    records = []
    cards = list(jsonl(checked("queries.jsonl")))
    for r, card in zip(jsonl(CROSS / "runs.jsonl"), cards, strict=True):
        q = card["id"]
        require(q == r["id"] and r["text"] == card["question"], "Development topic drift")
        arm = r["arms"]["B"]
        records.append(
            {
                "id": q,
                "text": r["text"],
                "english": r["english"],
                "filters": r["filters"],
                "criteria": card["criteria"],
                "runs": arm["runs"],
                "seed": card["seed_chunk_id"],
            }
        )
    return records, scores, [info[q, c] for q in grades for c in grades[q]]


def test_data():
    protocol = read_json(ROOT / "protocol.json")
    require(checksum(CARDS) == protocol["cards"], "Question cards changed")
    require(all(protocol[k] == v for k, v in signature().items()), "Settings changed")
    require(
        read_json(ROOT / "score_lock.json")
        == {"lock": checksum(ROOT / "lock.json"), "scores": checksum(SCORES)},
        "Changed score input",
    )
    records = []
    for q, card, r in zip(questions(), read_json(CARDS), locked(), strict=True):
        require(q["_id"] == card["id"] == r["id"] and q["text"] == card["text"] == r["text"], "Text")
        records.append({**r, "criteria": card["criteria"], "seed": card["seed"]})
    labels = combine()
    require(labels == list(jsonl(LABELS)), "Final vote drift")
    pool = {(r["query_id"], r["no"]): r["chunk_id"] for r in jsonl(POOL)}
    require(len(pool) == len(labels), "Duplicate pool ID")
    for r in labels:
        require(pool[r["query_id"], r["no"]] == r["chunk_id"], "Passage ID changed")
    return records, list(jsonl(SCORES)), labels


def rankings(r, scores, docs):
    native = r["runs"]
    all_ids = {m: validate_ranking(native[m]) for m in (*ROUTES, "rrf")}
    routes = {m: [docs[i] for i in all_ids[m]] for m in ROUTES}
    for group in routes.values():
        for d in group:
            require(all(d.metadata[k] == v for k, v in r["filters"].items()), "Source filter violated")
    expected = fuse_multi(routes, k=DEPTH, c=C)
    ids = all_ids["rrf"]
    require(ids == [d.id for d in expected] == scores["ids"], "Different rerank input")
    require(r["id"] == scores["id"], "Mismatched scores")
    langs = [docs[i].metadata["language"] for i in ids]
    reranked = orders(ids, langs, scores["zh"], scores["en"])
    if "rerank" in native:
        require(reranked["zh"] == validate_ranking(native["rerank"]), "Dev baseline drift")
    return {
        "bm25": all_ids["zh_bm25"],
        "dense": all_ids["zh_dense"],
        "rrf": ids,
        "zh": reranked["zh"],
        "en": reranked["en"],
    }, set().union(*(all_ids[m] for m in ROUTES))


def paired(group, field, alt, base, iterations=4000):
    # Resample questions together, never treat the top-k rows as independent queries.
    diffs = [r["metrics"]["5"][alt][field] - r["metrics"]["5"][base][field] for r in group]
    rng = random.Random(20261230)
    draws = sorted(fmean(rng.choices(diffs, k=len(diffs))) for _ in range(iterations))
    return {
        "metric": field,
        "base": base,
        "alt": alt,
        "delta": fmean(diffs),
        "lower": draws[iterations // 40],
        "upper": draws[iterations - 1 - iterations // 40],
        "better": sum(x > 1e-12 for x in diffs),
        "worse": sum(x < -1e-12 for x in diffs),
        "same": sum(abs(x) <= 1e-12 for x in diffs),
    }


def dataset(split, inputs, docs, english):
    records, scores, labels = inputs
    by_q = defaultdict(dict)
    for row in labels:
        q, c, g, quote = (row[k] for k in ["query_id", "chunk_id", "score", "quote"])
        require(c in docs and c not in by_q[q] and g in (0, 1, 2), (q, c))
        require(bool(g) == bool(quote) and quote in docs[c].page_content, (q, c, "Missing quote"))
        by_q[q][c] = row
    require(set(by_q) == {r["id"] for r in records} and len(by_q) == len(records), "Wrong topic set")
    queries, traces, per_query = [], [], []
    for r, values in zip(records, scores, strict=True):
        q = r["id"]
        runs, pool = rankings(r, values, docs)
        grades = {c: v["score"] for c, v in by_q[q].items()}
        require(pool <= grades.keys(), "Unreviewed retrievals")
        require(r["seed"] in grades and 2 in grades.values(), "Check pool or question quality for " + q)
        metrics = {}
        for k in CUTOFFS:
            stats = {m: evaluate(run, grades, english, k) for m, run in runs.items()}
            metrics[str(k)] = stats
            for m, stat in stats.items():
                per_query.append(
                    {
                        "split": split,
                        "id": q,
                        "method": m,
                        "k": k,
                        **stat,
                        "known_direct": sum(v == 2 for v in grades.values()),
                        "first": next((i for i, c in enumerate(runs[m][:k], 1) if grades[c] == 2), ""),
                    }
                )
        for cid, g in grades.items():
            if g != 2:
                continue
            places = {m: v.index(cid) + 1 if cid in v else "" for m, v in runs.items()}
            traces.append(
                {
                    "split": split,
                    "id": q,
                    "chunk": cid,
                    "language": docs[cid].metadata["language"],
                    "in_union": int(cid in pool),
                    **places,
                }
            )
        queries.append(
            {
                "id": q,
                "text": r["text"],
                "english": r["english"],
                "criteria": r["criteria"],
                "docs": [{"id": cid, **detail(docs[cid], by_q[q][cid])} for cid in sorted(grades)],
                "runs": runs,
                "metrics": metrics,
            }
        )
    return queries, traces, per_query


def summarize(split, topics):
    return [
        {"split": split, "method": m, "k": k, **aggregate([q["metrics"][str(k)][m] for q in topics])}
        for k in CUTOFFS
        for m in METHODS
    ]


def build():
    docs = corpus()
    english = {i for i, d in docs.items() if d.metadata["language"] == "en"}
    data, files, counts = {}, {}, {}
    by_topic, traces, results, intervals = [], [], [], []
    query_lines = []
    for split, inputs in (("dev", dev_data()), ("test", test_data())):
        topics, direct, per_query = dataset(split, inputs, docs, english)
        require(len(topics) == (20 if split == "dev" else 30), "Wrong split size")
        data[split] = topics
        by_topic.extend(per_query)
        traces.extend(direct)
        results.extend(summarize(split, topics))
        for base, alt in (("rrf", "zh"), ("zh", "en")):
            for field in MACRO:
                intervals.append({"split": split, **paired(topics, field, alt, base)})
        query_lines.extend({"_id": q["id"], "text": q["text"]} for q in topics)
        qrels = ["query-id\tcorpus-id\tscore\n"]
        for q in topics:
            qrels.extend(f"{q['id']}\t{d['id']}\t{d['grade']}\n" for d in q["docs"])
        files["beir/qrels/" + split + ".tsv"] = "".join(qrels)
        for m in METHODS:
            files[f"runs/{split}_{m}.jsonl"] = lines(
                {"id": q["id"], "ids": q["runs"][m]} for q in topics
            )
        counts[split] = {
            "questions": len(topics),
            "judgments": len(qrels) - 1,
            "grades": Counter(d["grade"] for q in topics for d in q["docs"]),
            "direct_languages": Counter(r["language"] for r in direct),
            "pool_hits": sum(t["in_union"] for t in direct),
            "rrf_hits": sum(bool(t["rrf"]) for t in direct),
            "scope_questions": [r["id"] for r in inputs[0] if r["filters"]],
        }
    require(
        len({q["text"] for q in query_lines}) == len({q["_id"] for q in query_lines}) == 50,
        "Overlapping questions",
    )
    files["beir/queries.jsonl"] = lines(query_lines)
    files["beir/corpus.jsonl"] = lines(
        {
            "_id": i,
            "title": "",
            "text": d.page_content,
            "metadata": {
                k: d.metadata[k] for k in ("organization", "language", "collection", "source_id")
            },
        }
        for i, d in docs.items()
    )
    files["metrics.csv"] = csv_text(results)
    files["per_query.csv"] = csv_text(by_topic)
    files["direct_ranks.csv"] = csv_text(traces)
    files["paired_at_5.csv"] = csv_text(intervals)
    counts["test"].update(
        {
            "modes": Counter(r["plan"]["mode"] for r in jsonl(PLANS)),
            "agreement": sum(r["qwen"] == r["review"] for r in jsonl(LABELS)),
            "adjudications": sum(r["adjudicated"] for r in jsonl(LABELS)),
            "seed_sources": Counter(docs[r["seed"]].metadata["collection"] for r in read_json(CARDS)),
        }
    )
    files["summary.json"] = encode({"counts": counts, "metrics": results}) + "\n"
    marker = "__RELEASE50__"
    template = Path(__file__).with_name("release50_view.html").read_text(encoding="utf-8-sig")
    require(template.count(marker) == 1, "Missing browser template marker")
    files["index.html"] = template.replace(marker, encode(data).replace("<", r"\u003c"))
    sources = [
        CARDS,
        PLANS,
        SCORES,
        PACKET,
        POOL,
        FIRST,
        DECISIONS,
        LABELS,
        ROOT / "protocol.json",
        ROOT / "lock.json",
        ROOT / "similarity.csv",
        ROOT / "pool_lock.json",
        ROOT / "score_lock.json",
        CROSS / "manifest.json",
        CROSS.parent / "bilingual_v2/manifest.json",
        *[REVIEW / (q["id"] + ".json") for q in data["test"]],
    ]
    files["manifest.json"] = (
        encode(
            {
                "inputs": {p.relative_to(DATA.parent).as_posix(): checksum(p) for p in sources},
                "artifacts": {name: sha(s.encode()) for name, s in files.items()},
            }
        )
        + "\n"
    )
    return files, counts, results


def publish(check):
    files, counts, results = build()
    for name, text in files.items():
        path = ROOT / name
        if check or (ROOT / "manifest.json").exists():
            require(path.read_bytes() == text.encode(), "Changed output: " + name)
        else:
            write(path, text)
    print("Verified" if check else "Exported", encode(counts))
    for r in results:
        if r["k"] == 5:
            print(r["split"], r["method"], *(round(r[x], 5) for x in (*MACRO, "found", "en")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    publish(cli.parse_args().check)
