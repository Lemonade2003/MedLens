"""Collect a fresh question-only B run. No relevance data enters the scorer."""

import argparse
from pathlib import Path

from medlens.llm import MODEL
from medlens.loading.base import DATA, checksum, encode, jsonl, read_json, require, sha
from medlens.retrieval.bm25 import load_index
from medlens.retrieval.cross_query import validate
from medlens.retrieval.multilingual import fuse_multi, prepare, recall
from medlens.retrieval.query import MedicalQuery, build_query
from medlens.retrieval.rerank import BGEReranker
from medlens.retrieval.scope import resolve_filters
from medlens.vectorstore.store import load_store

from .cross_translate import translate
from .files import corpus, rows, save
from .gateway import ask, parallel
from .rank_run import DEPTH, C, checked, serialize, signature

ROOT = DATA / "benchmark/release50"
CARDS = Path(__file__).with_name("release50_cards.json")
TEXT = ROOT / "test_queries.jsonl"
PLANS = ROOT / "plans.jsonl"
HITS = ROOT / "candidates.jsonl"
SCORES = ROOT / "scores.jsonl"


def freeze():
    cards = read_json(CARDS)
    docs = corpus()
    dev = list(jsonl(checked("beir/queries.jsonl")))
    require([q["id"] for q in cards] == [f"T{i:02}" for i in range(1, 31)], "Question IDs")
    require(len({q["text"] for q in dev + cards}) == 50, "Duplicate question")
    for q in cards:
        doc = docs[q["seed"]]
        require(q["quote"] and q["quote"] in doc.page_content, q["id"])
        f = resolve_filters(q["text"])
        require(all(doc.metadata[k] == v for k, v in f.items()), "Scope error")
    inputs = [{"_id": q["id"], "text": q["text"]} for q in cards]
    if TEXT.exists():
        require(inputs == list(jsonl(TEXT)), "Preserve released questions")
    else:
        rows(TEXT, inputs)
    lock = {
        **signature(),
        "cards": checksum(CARDS),
        "questions": checksum(TEXT),
        "arm": "B",
        "primary": "zh",
        "alternate": "en",
        "cutoffs": [1, 3, 5, 10],
        "judge_pool": "4 routes @10 + seed and up to 6 neighbours, per question",
    }
    target = ROOT / "protocol.json"
    if target.exists():
        require(read_json(target) == lock, "Protocol drift")
    else:
        save(target, lock)
    print("Locked 30 new questions, 20 development questions.")


def questions():
    lock = read_json(ROOT / "protocol.json")
    require(checksum(TEXT) == lock["questions"], "Question drift")
    return list(jsonl(TEXT))


def question_translation(text):
    if text.count("？") + text.count("?") <= 1:
        return translate(text, cache_root=ROOT)

    # B uses only the full sentence. A two-part source may yield two English questions.
    def validate_compound(result):
        require(set(result) == {"english"}, "English text only")
        target = result["english"].strip()
        require(target.count("?") in (1, 2), "Wrong clause count")
        validate(text, {"english": target[:-1].replace("?", ",") + target[-1:], "terms": []})
        return {"english": target, "terms": []}

    return ask(
        MODEL,
        "Translate the entire Chinese lab-test question into English, preserving both subquestions, "
        "names, numbers and any source constraint. No answers or new information. One line in English. "
        'Respond only with JSON {"english": "first question? second question?"}.',
        encode({"question": text}),
        validate_compound,
        stage="compound_en",
        cache_root=ROOT,
        tokens=3072,
        retries=2,
    )


def preprocess():
    def process(q):
        text = q["text"]
        path = ROOT / "work" / "plan" / (sha(encode([text, MODEL]).encode()) + ".json")
        if not path.is_file():
            plan = build_query(text)
            reason = plan.fallback_reason or ""
            require(
                not reason.startswith(("http_", "API", "configuration")),
                "API connection: " + reason,
            )
            save(path, plan.model_dump())
        plan = MedicalQuery.model_validate(read_json(path))
        require(plan.original_query == text, "Plan mismatch")
        translated = question_translation(text)
        print(q["_id"], plan.mode, translated["english"], flush=True)
        return {"id": q["_id"], "model": MODEL, "plan": plan.model_dump(), **translated}

    rows(PLANS, parallel(questions(), process, workers=4))


def collect():
    plans = list(jsonl(PLANS))
    bm, store = load_index(), load_store()
    output = []
    for q, item in zip(questions(), plans, strict=True):
        plan = MedicalQuery.model_validate(item["plan"])
        require(item["id"] == q["_id"] and q["text"] == plan.original_query, "Plan mismatch")
        require(plan.filters == resolve_filters(q["text"]), "Scope changed")
        routes = recall(plan, item, "B", bm25=bm, store=store, k=DEPTH)
        results = {m: serialize(h, "bm25" if m.endswith("bm25") else "faiss") for m, h in routes.items()}
        results["rrf"] = serialize(fuse_multi(routes, k=DEPTH, c=C), "rrf")
        output.append(
            {
                "id": q["_id"],
                "queries": prepare(plan, item, "B"),
                "runs": results,
                "text": q["text"],
                "english": item["english"],
                "filters": plan.filters,
            }
        )
        print(q["_id"], "recalled", flush=True)
    rows(HITS, output)
    save(
        ROOT / "lock.json",
        {"protocol": checksum(ROOT / "protocol.json"), "plans": checksum(PLANS), "hits": checksum(HITS)},
    )


def locked():
    require(
        read_json(ROOT / "lock.json")
        == {
            "protocol": checksum(ROOT / "protocol.json"),
            "plans": checksum(PLANS),
            "hits": checksum(HITS),
        },
        "Candidate drift",
    )
    return list(jsonl(HITS))


def rank():
    items, docs, scorer = locked(), corpus(), BGEReranker()
    output = []
    lock = checksum(ROOT / "lock.json")
    for item in items:
        ids = [x["id"] for x in item["runs"]["rrf"]]
        values = {"id": item["id"], "ids": ids}
        for field, lang in (("text", "zh"), ("english", "en")):
            path = ROOT / "work" / lock / lang / (item["id"] + ".json")
            if not path.exists():
                save(path, scorer.score(item[field], [docs[i].page_content for i in ids]))
            values[lang] = read_json(path)
        print(item["id"], len(ids), "reranked", flush=True)
        output.append(values)
    require(items == locked(), "Retrieval inputs changed")
    rows(SCORES, output)
    save(ROOT / "score_lock.json", {"lock": lock, "scores": checksum(SCORES)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    stages = {"freeze": freeze, "plans": preprocess, "collect": collect, "rank": rank}
    cli.add_argument("stage", choices=stages)
    cli.add_argument("--online", action="store_true")
    opts = cli.parse_args()
    if opts.stage == "plans" and not opts.online:
        cli.error("plans needs --online for API question processing")
    require(not (ROOT / "manifest.json").exists(), "Keep the published release intact")
    stages[opts.stage]()
