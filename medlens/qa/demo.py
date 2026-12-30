"""Replay a few public questions. Each stage is reusable and avoids exposing the API key."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from medlens.chunking.corpus import read_inputs
from medlens.llm import MODEL
from medlens.loading.base import DATA, encode, jsonl, read_json, require, sha

from .context import build_context, validate_answer
from .generation import SYSTEM, generate
from .pipeline import Retriever, plan_question

ROOT = DATA / "qa/basic"
WORK = ROOT / "work"
SELECTED = ("P02", "P16", "T13", "T21", "T26", "P06")


def save(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(encode(value) + "\n", encoding="utf8", newline="\n")
    temp.replace(path)


def tasks():
    queries = {x["_id"]: x["text"] for x in jsonl(DATA / "benchmark/release50/beir/queries.jsonl")}
    return [(i, queries[i]) for i in SELECTED]


def plans():
    def one(task):
        key, question = task
        path = WORK / "plans" / (key + ".json")
        if not path.exists():
            save(path, plan_question(question))
        result = read_json(path)
        require(
            result["model"] == MODEL and result["plan"]["original_query"] == question, "Changed topic"
        )
        print(key, result["plan"]["mode"], result["english"], flush=True)

    with ThreadPoolExecutor(max_workers=3) as executor:
        list(executor.map(one, tasks()))


def retrieve():
    engine = Retriever()
    for key, question in tasks():
        request = read_json(WORK / "plans" / (key + ".json"))
        info, hits = engine.retrieve(request)
        require(info["question"] == question, "Different question")
        save(
            WORK / "retrieval" / (key + ".json"),
            {
                "info": info,
                "hits": [
                    {"id": d.id, "rrf": d.metadata["rrf"], "rerank": d.metadata["rerank"]} for d in hits
                ],
            },
        )
        print(key, "RRF and rerank", len(hits), flush=True)


def packets():
    docs, digest = read_inputs()
    index = {d.id: d for d in docs}
    for key, question in tasks():
        item = read_json(WORK / "retrieval" / (key + ".json"))
        info = item["info"]
        require(question == info["question"], "Stale question")
        hits = []
        for h in item["hits"]:
            original = index[h["id"]]
            meta = {**original.metadata, "rrf": h["rrf"], "rerank": h["rerank"]}
            hits.append(original.model_copy(update={"metadata": meta}))
        context = build_context(question, hits)
        signature = sha(encode([MODEL, SYSTEM, context["prompt"]]).encode())
        yield {
            "id": key,
            "model": MODEL,
            **info,
            **context,
            "request_sha256": signature,
            "corpus_sha256": digest,
        }


def checked(item):
    result = read_json(WORK / "results" / (item["id"] + ".json"))
    require(
        all(result[k] == v for k, v in item.items()), "Saved result does not match current retrieval"
    )
    validate_answer({k: result[k] for k in ("status", "claims", "gap")}, item["sources"])
    return result


def generate_samples():
    def one(item):
        key = item["id"]
        path = WORK / "results" / (key + ".json")
        if path.exists() and read_json(path)["request_sha256"] == item["request_sha256"]:
            old = read_json(path)
            save(path, {**old, **item})
        else:
            save(path, {**item, **generate(item)})
        result = checked(item)
        print(key, result["status"], len(result["sources"]), result["usage"], flush=True)

    with ThreadPoolExecutor(max_workers=3) as executor:
        list(executor.map(one, packets()))
