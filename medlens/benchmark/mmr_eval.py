"""Replay release50 on B / zh. No LLM, embedding, reranker inference or compression."""

import argparse
import csv
from math import isclose
from pathlib import Path
from statistics import fmean

from medlens.loading.base import DATA, checksum, encode, jsonl, read_json, require, sha
from medlens.qa.context import MAX_CHARS, TOP_K, build_context
from medlens.retrieval.mmr import Slate, VectorLookup
from medlens.vectorstore.store import OUTPUT, load_store, validate

from .files import CORPUS_SHA, corpus, write
from .rank_eval import csv_text, detail
from .rank_metrics import aggregate, evaluate
from .release50_eval import dev_data, lines, rankings, test_data
from .release50_score import _judgments

BASE = DATA / "benchmark/release50"
OUT = DATA / "benchmark/mmr50"
GRID = tuple(i / 20 for i in range(20, -1, -1))
TEMPLATE = Path(__file__).with_name("mmr_view.html")


def frozen():
    manifest = read_json(BASE / "manifest.json")
    for name in [
        "beir/queries.jsonl",
        "metrics.csv",
        *[f"beir/qrels/{s}.tsv" for s in ("dev", "test")],
        *[f"runs/{s}_zh.jsonl" for s in ("dev", "test")],
    ]:
        require(checksum(BASE / name) == manifest["artifacts"][name], "Release drift: " + name)
    require(
        checksum(BASE / "scores.jsonl") == manifest["inputs"]["data/benchmark/release50/scores.jsonl"],
        "Score drift",
    )
    require(
        read_json(BASE / "protocol.json")["inputs"]["indexes/faiss/manifest.json"]
        == checksum(OUTPUT / "manifest.json"),
        "FAISS snapshot drift",
    )
    texts = {r["_id"]: r["text"] for r in jsonl(BASE / "beir/queries.jsonl")}
    with (BASE / "metrics.csv").open(encoding="utf-8-sig", newline="") as f:
        refs = {r["split"]: r for r in csv.DictReader(f) if r["method"] == "zh" and r["k"] == str(TOP_K)}
    return texts, refs


def group_stats(split, topics, slot):
    rows = [q["results"][slot] for q in topics]
    pairs = [(q["results"][0], r) for q, r in zip(topics, rows, strict=True)]
    return {
        "split": split,
        "lambda": GRID[slot],
        "n": len(topics),
        **aggregate(rows),
        "hits": sum(r["hit"] for r in rows),
        "direct_total": sum(q["known"] for q in topics),
        "zero": sum(r["zero"] for r in rows),
        "slots": sum(len(r["top"]) for r in rows),
        "cosine": fmean(r["cosine"] for r in rows),
        "bge_tokens": fmean(r["bge_tokens"] for r in rows),
        "chars": fmean(r["chars"] for r in rows),
        "gained": sum(r["found"] > b["found"] for b, r in pairs),
        "lost": sum(r["found"] < b["found"] for b, r in pairs),
        "changed": sum(set(r["top"]) != set(b["top"]) for b, r in pairs),
        "reordered": sum(r["top"] != b["top"] for b, r in pairs),
    }


def experiment(split, inputs, docs, lookup, languages, texts):
    records, scores, labels = inputs
    gold = _judgments(BASE / "beir", split, languages)
    notes = {(x["query_id"], x["chunk_id"]): x for x in labels}
    baseline = {r["id"]: r["ids"] for r in jsonl(BASE / f"runs/{split}_zh.jsonl")}
    english = {i for i, lang in languages.items() if lang == "en"}
    topics = []
    for topic, raw in zip(records, scores, strict=True):
        q = topic["id"]
        ids = rankings(topic, raw, docs)[0]["zh"]
        require(ids == baseline[q] and texts[q] == topic["text"], q + " changed slate")
        logits = dict(zip(raw["ids"], raw["zh"], strict=True))
        hits = []
        for rank, cid in enumerate(ids, 1):
            d = docs[cid]
            meta = {
                **d.metadata,
                "rerank": {"rank": rank, "score": logits[cid]},
                "rrf": {"rank": raw["ids"].index(cid) + 1, "ranks": {}},
            }
            hits.append(d.model_copy(update={"metadata": meta}))
        slate = Slate.prepare(hits, lookup)
        # Only rerank positions, logits and the stored vectors are available to select().
        runs = [slate.select(w) for w in GRID]
        require([d.id for d in runs[0]] == ids, "Lambda 1 changed rerank order")
        grades = gold[q]
        details = []
        for i, d in enumerate(hits):
            note = notes[q, d.id]
            require(note["score"] == grades[d.id] and note["quote"] in d.page_content, "Qrel mismatch")
            details.append(
                {
                    "id": d.id,
                    **detail(d, note),
                    "locator": d.metadata.get("locator", ""),
                    "rrf": d.metadata["rrf"]["rank"],
                    "logit": logits[d.id],
                    "rel": float(slate.relevance[i]),
                    "tokens": d.metadata["token_count"],
                }
            )
        results = []
        for run in runs:
            context = build_context(topic["text"], run)
            selected = [r["id"] for r in context["sources"]]
            order = [d.metadata["rerank"]["rank"] for d in run]
            top = order[: len(selected)]
            require(selected == [d.id for d in run[:TOP_K]], "Unexpected context truncation: " + q)
            require(
                order[0] == 1 and sorted(order) == list(range(1, len(hits) + 1)), "Invalid permutation"
            )
            pairs = [float(slate.cosine[i - 1, j - 1]) for n, i in enumerate(top) for j in top[:n]]
            require(pairs, "Need at least two passages to measure redundancy")
            results.append(
                {
                    **evaluate(selected, grades, english, TOP_K),
                    "order": order,
                    "top": top,
                    "zero": sum(grades[c] == 0 for c in selected),
                    "cosine": fmean(pairs),
                    "bge_tokens": sum(d.metadata["token_count"] for d in run[:TOP_K]),
                    "chars": context["context_chars"],
                }
            )
        topics.append(
            {
                "id": q,
                "split": split,
                "question": topic["text"],
                "docs": details,
                "known": sum(g == 2 for g in grades.values()),
                "cos": slate.cosine.tolist(),
                "results": results,
            }
        )
    require(set(gold) == set(baseline) == {r["id"] for r in topics}, "Topic mismatch")
    return topics


def analyze():
    texts, refs = frozen()
    docs = corpus()
    store = load_store()
    validate(store, list(docs.values()))
    lookup = VectorLookup(store)
    langs = {i: d.metadata["language"] for i, d in docs.items()}
    topics = []
    metrics = []
    for split, fn, count in (("dev", dev_data, 20), ("test", test_data, 30)):
        batch = experiment(split, fn(), docs, lookup, langs, texts)
        require(len(batch) == count, "Unexpected split size")
        baseline = group_stats(split, batch, 0)
        for name in ("hit", "recall", "ndcg", "mrr", "found", "en"):
            require(
                isclose(baseline[name], float(refs[split][name]), abs_tol=1e-10),
                f"{split} baseline {name}",
            )
        topics.extend(batch)
        metrics.extend(group_stats(split, batch, i) for i in range(len(GRID)))
    require(len(texts) == len(topics) == len({q["id"] for q in topics}) == 50, "Expected release50")
    metrics.extend(group_stats("all", topics, i) for i in range(len(GRID)))
    return {"weights": GRID, "topics": topics, "metrics": metrics}


def export(data, *, check):
    per = []
    for q in data["topics"]:
        for w, r in zip(GRID, q["results"], strict=True):
            per.append(
                {
                    "split": q["split"],
                    "id": q["id"],
                    "lambda": w,
                    **{k: v for k, v in r.items() if k not in ("order", "top")},
                    "known": q["known"],
                    "rerank_positions": " ".join(map(str, r["top"])),
                    "selected_ids": " ".join(q["docs"][i - 1]["id"] for i in r["top"]),
                }
            )
    text = encode(data)
    template = TEMPLATE.read_text(encoding="utf8")
    require(template.count("__MMR_DATA__") == 1, "Missing page slot")
    files = {
        "metrics.csv": csv_text(data["metrics"]),
        "per_query.csv": csv_text(per),
        "results.json": text + "\n",
        "index.html": template.replace("__MMR_DATA__", text.replace("<", r"\u003c")),
    }
    for split in ("dev", "test"):
        for i, w in enumerate(GRID):
            files[f"runs/{split}_{w:.2f}.jsonl"] = lines(
                {"id": q["id"], "ids": [q["docs"][n - 1]["id"] for n in q["results"][i]["top"]]}
                for q in data["topics"]
                if q["split"] == split
            )
    manifest = {
        "lambda": GRID,
        "k": TOP_K,
        "max_chars": MAX_CHARS,
        "fixed_first": True,
        "score": "sigmoid(zh logit)",
        "redundancy": "max cosine to selected",
        "candidate_slots": sum(len(q["docs"]) for q in data["topics"]),
        "compression": False,
        "corpus": CORPUS_SHA,
        "release": checksum(BASE / "manifest.json"),
        "faiss": checksum(OUTPUT / "index.faiss"),
        "dev_scores": checksum(DATA / "benchmark/bilingual_v2/scores.jsonl"),
        "test_scores": checksum(BASE / "scores.jsonl"),
        "sha256": {k: sha(v.encode()) for k, v in files.items()},
    }
    files["manifest.json"] = encode(manifest) + "\n"
    for name, body in files.items():
        if check:
            require((OUT / name).read_bytes() == body.encode(), "Changed output: " + name)
        else:
            write(OUT / name, body)
    print(f"{len(data['topics'])} topics, {len(per)} comparisons, {len(files)} files, check={check}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Recompute and compare, never write")
    args = parser.parse_args()
    export(analyze(), check=args.check)


if __name__ == "__main__":
    main()
