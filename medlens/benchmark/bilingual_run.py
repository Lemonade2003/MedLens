"""Score the fixed B slate with two questions. No answers or judgments enter scoring."""

import math
from pathlib import Path
from time import perf_counter

from medlens.loading.base import DATA, checksum, encode, jsonl, read_json, require, sha
from medlens.retrieval.rerank import HASHES, MODEL, REVISION, BGEReranker

from .files import CORPUS_SHA, corpus, rows, save
from .rank_metrics import validate_ranking

CROSS = DATA / "benchmark/cross_v2"
OUT = DATA / "benchmark/bilingual_v2"
SCORES = OUT / "scores.jsonl"
CONFIG = OUT / "config.json"


def source():
    config = read_json(CROSS / "config.json")
    manifest = read_json(CROSS / "manifest.json")
    for name in ("runs.jsonl", "config.json"):
        require(checksum(CROSS / name) == manifest["inputs"][name], name)
    require(
        config["run_sha256"] == checksum(CROSS / "runs.jsonl")
        and config["translation_sha256"] == checksum(CROSS / "translations.jsonl")
        and config["route_k"] == config["fusion_k"] == 10
        and config["rrf_c"] == 60
        and config["reranker"] == HASHES,
        "Not the original B run",
    )
    translations = {r["id"]: r for r in jsonl(CROSS / "translations.jsonl")}
    candidates = []
    for r in jsonl(CROSS / "runs.jsonl"):
        q = r["id"]
        require(all(r[k] == translations[q][k] for k in ("text", "english")), q)
        group = r["arms"]["B"]
        require(set(group["queries"]) == {"zh_bm25", "zh_dense", "en_bm25", "en_dense"}, q)
        ids = validate_ranking(group["runs"]["rrf"])
        require(len(ids) > 0 and set(ids) == set(validate_ranking(group["runs"]["rerank"])), q)
        candidates.append({"id": q, "text": r["text"], "english": r["english"], "ids": ids})
    require(len(candidates) == len({r["id"] for r in candidates}) == 20, "Topic count changed")
    require(sum(len(r["ids"]) for r in candidates) == 192, "Candidate count changed")
    return candidates


def signature(items):
    return {
        "source": checksum(CROSS / "runs.jsonl"),
        "source_arm": "B",
        "frozen_slate": sha(encode(items).encode()),
        "translations": checksum(CROSS / "translations.jsonl"),
        "corpus": CORPUS_SHA,
        "model": MODEL,
        "revision": REVISION,
        "hashes": HASHES,
        "provider": "CPUExecutionProvider",
        "scorer": checksum(Path(BGEReranker.score.__code__.co_filename)),
    }


def validate_scores(records, items):
    baseline = {r["id"]: r["arms"]["B"]["runs"]["rerank"] for r in jsonl(CROSS / "runs.jsonl")}
    for row, item in zip(records, items, strict=True):
        q = item["id"]
        require(row["id"] == q and row["ids"] == item["ids"], "Input drift")
        for view in ("zh", "en"):
            require(len(row[view]) == len(row["ids"]) and all(map(math.isfinite, row[view])), q)
        order = sorted(range(len(row["ids"])), key=row["zh"].__getitem__, reverse=True)
        require(
            [row["ids"][i] for i in order] == [h["id"] for h in baseline[q]], "Baseline rank drift " + q
        )
        require(
            all(
                math.isclose(row["zh"][i], h["score"], abs_tol=1e-6, rel_tol=1e-6)
                for i, h in zip(order, baseline[q], strict=True)
            ),
            "Baseline score drift " + q,
        )


def verified():
    items = source()
    require(read_json(CONFIG) == {**signature(items), "scores": checksum(SCORES)}, "Configuration drift")
    records = list(jsonl(SCORES))
    validate_scores(records, items)
    return items, records


def run():
    items = source()
    settings = signature(items)
    save(OUT / "slates.json", items)
    docs = corpus()
    scorer = BGEReranker()
    records = []
    for item in items:
        q = item["id"]
        passages = [docs[c].page_content for c in item["ids"]]
        row = {"id": q, "ids": item["ids"], "seconds": {}}
        for view in ("zh", "en"):
            query = item["text" if view == "zh" else "english"]
            key = sha(encode([settings, q, view, query, item["ids"]]).encode())
            path = OUT / "work" / view / (key + ".json")
            if not path.is_file():
                start = perf_counter()
                values = scorer.score(query, passages)
                save(path, {"values": values, "seconds": perf_counter() - start})
            cached = read_json(path)
            row[view] = cached["values"]
            row["seconds"][view] = cached["seconds"]
        records.append(row)
        print(q, len(passages), round(sum(row["seconds"].values()), 2), "s", flush=True)
    require(settings == signature(source()), "Inputs changed")
    validate_scores(records, items)
    rows(SCORES, records)
    save(CONFIG, {**settings, "scores": checksum(SCORES)})
    verified()
    print("Verified Chinese baseline and both sets of scores for all 192 candidates.")


if __name__ == "__main__":
    run()
