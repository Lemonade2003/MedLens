"""Run the product's four ranking stages. No judgments or seed evidence enter this module."""

from time import perf_counter

from medlens.loading.base import DATA, checksum, jsonl, read_json, require
from medlens.retrieval.bm25 import load_index
from medlens.retrieval.fusion import fuse
from medlens.retrieval.query import MedicalQuery
from medlens.retrieval.rerank import HASHES, BGEReranker, rerank
from medlens.retrieval.routes import retrieve
from medlens.vectorstore.store import load_store

from .files import rows, save

PILOT = DATA / "benchmark/pilot_v2"
OUT = DATA / "benchmark/retrieval_v2"
DEPTH = 10
C = 60
METHODS = ("bm25", "dense", "rrf", "rerank")


def checked(name):
    path = PILOT / name
    require(checksum(path) == read_json(PILOT / "manifest.json")["sha256"][name], "Changed: " + name)
    return path


def inputs():
    queries = list(jsonl(checked("beir/queries.jsonl")))
    parsed = list(jsonl(checked("plans.jsonl")))
    plans = {p["query_id"]: MedicalQuery.model_validate(p["plan"]) for p in parsed}
    require(len(queries) == len(parsed) == len(plans) == 20, "Expected 20 questions")
    require({q["_id"] for q in queries} == set(plans), "Query ID mismatch")
    for q in queries:
        plan = plans[q["_id"]]
        require(plan.original_query == q["text"] and plan.mode == "structured", q["_id"])
        yield q["_id"], plan


def signature():
    paths = [PILOT / "plans.jsonl", PILOT / "beir/queries.jsonl", DATA / "chunks/indexable.jsonl"]
    paths.extend(DATA / "indexes" / name / "manifest.json" for name in ("bm25", "faiss"))
    return {
        "inputs": {p.relative_to(DATA).as_posix(): checksum(p) for p in paths},
        "reranker": HASHES,
        "route_k": DEPTH,
        "fusion_k": DEPTH,
        "rrf_c": C,
    }


def serialize(docs, key):
    return [{"id": d.id, "score": d.metadata[key]["score"]} for d in docs]


def run():
    config = signature()
    plans = list(inputs())
    sparse, dense, scorer = load_index(), load_store(), BGEReranker()
    result = []
    for qid, plan in plans:
        t0 = perf_counter()
        routes = retrieve(plan, k=DEPTH, bm25=sparse, store=dense)
        t1 = perf_counter()
        mixed = fuse(routes, k=DEPTH, c=C)
        t2 = perf_counter()
        final = rerank(plan.original_query, mixed, k=DEPTH, scorer=scorer)
        t3 = perf_counter()
        timings = {"routes": t1 - t0, "fusion": t2 - t1, "rerank": t3 - t2}
        runs = {
            "bm25": serialize(routes["bm25"], "bm25"),
            "dense": serialize(routes["faiss"], "faiss"),
            "rrf": serialize(mixed, "rrf"),
            "rerank": serialize(final, "rerank"),
        }
        result.append({"id": qid, "runs": runs, "seconds": timings})
        print(qid, [len(h) for h in runs.values()], f"rerank {t3 - t2:.2f}s", flush=True)
    require(config == signature(), "Input drift")
    rows(OUT / "runs.jsonl", result)
    save(OUT / "config.json", {**config, "run_sha256": checksum(OUT / "runs.jsonl")})


if __name__ == "__main__":
    run()
