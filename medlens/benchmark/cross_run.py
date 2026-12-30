"""Cross-language ablation: collect ranks with no labels, then score the fused finalists."""

import argparse
from pathlib import Path
from time import perf_counter

from medlens.llm import MODEL
from medlens.loading.base import checksum, encode, jsonl, read_json, require, sha
from medlens.retrieval.bm25 import load_index
from medlens.retrieval.multilingual import fuse_multi, prepare, recall
from medlens.retrieval.rerank import BGEReranker, rerank
from medlens.vectorstore.store import load_store

from .cross_translate import ROOT, validate
from .files import corpus, rows, save
from .rank_run import DEPTH, C, inputs, serialize, signature

GROUPS = ("base", "A", "B", "C")
TRANSLATIONS = ROOT / "translations.jsonl"
CANDIDATES = ROOT / "candidates.jsonl"
RUNS = ROOT / "runs.jsonl"


def setup():
    return {
        **signature(),
        "translation_sha256": checksum(TRANSLATIONS),
        "engine_sha256": checksum(Path(prepare.__code__.co_filename)),
    }


def collect():
    sig = setup()
    plans = dict(inputs())
    translations = list(jsonl(TRANSLATIONS))
    require([r["id"] for r in translations] == list(plans), "Wrong translations")
    bm, store = load_index(), load_store()
    result = []
    for tr in translations:
        q = tr["id"]
        plan = plans[q]
        require(tr["model"] == MODEL and tr["text"] == plan.original_query, "Question drift")
        validate(plan.original_query, {k: tr[k] for k in ("terms", "english")})
        cache, arms = {}, {}
        for arm in GROUPS:
            routes = recall(plan, tr, arm, bm25=bm, store=store, k=DEPTH, cache=cache)
            scores = {
                m: serialize(hits, "bm25" if m.endswith("bm25") else "faiss")
                for m, hits in routes.items()
            }
            scores["rrf"] = serialize(fuse_multi(routes, k=DEPTH, c=C), "rrf")
            arms[arm] = {"queries": prepare(plan, tr, arm), "runs": scores}
        result.append({**tr, "filters": plan.filters, "arms": arms})
        print(q, len(cache), "query pairs", flush=True)
    require(sig == setup(), "Snapshot drift")
    rows(CANDIDATES, result)
    save(ROOT / "lock.json", {**sig, "candidates_sha256": checksum(CANDIDATES)})


def frozen():
    lock = read_json(ROOT / "lock.json")
    require(lock == {**setup(), "candidates_sha256": checksum(CANDIDATES)}, "Candidate mismatch")
    return list(jsonl(CANDIDATES))


def rank():
    source = frozen()
    docs, scorer = corpus(), BGEReranker()
    for row in source:
        for arm in GROUPS:
            routes = row["arms"][arm]["runs"]
            ids = [h["id"] for h in routes["rrf"]]
            key = sha(encode([row["text"], ids, signature_record()]).encode())
            path = ROOT / "work" / "rerank" / (key + ".json")
            if not path.exists():
                start = perf_counter()
                final = rerank(row["text"], [docs[c] for c in ids], k=DEPTH, scorer=scorer)
                save(path, {"hits": serialize(final, "rerank"), "seconds": perf_counter() - start})
            top = read_json(path)["hits"]
            require(len(ids) == len(top) and set(ids) == {v["id"] for v in top}, "Rerank changed pool")
            routes["rerank"] = top
        print(row["id"], "reranked", flush=True)
    frozen()
    rows(RUNS, source)
    save(ROOT / "config.json", {**read_json(ROOT / "lock.json"), "run_sha256": checksum(RUNS)})


def signature_record():
    lock = read_json(ROOT / "lock.json")
    return [
        lock["inputs"]["chunks/indexable.jsonl"],
        lock["reranker"],
        checksum(Path(rerank.__code__.co_filename)),
    ]


def check():
    source = frozen()
    require(
        read_json(ROOT / "config.json")
        == {**read_json(ROOT / "lock.json"), "run_sha256": checksum(RUNS)},
        "Run mismatch",
    )
    for src, row in zip(source, jsonl(RUNS), strict=True):
        for a in GROUPS:
            hits = row["arms"][a]["runs"].pop("rerank")
            ids = [h["id"] for h in src["arms"][a]["runs"]["rrf"]]
            key = sha(encode([row["text"], ids, signature_record()]).encode())
            require(read_json(ROOT / "work" / "rerank" / (key + ".json"))["hits"] == hits, "Run drift")
        require(src == row, "Input mismatch")
    print("Verified", len(source), "queries x", len(GROUPS), "arms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("collect", "rank", "check"))
    action = parser.parse_args().stage
    {"collect": collect, "rank": rank, "check": check}[action]()
