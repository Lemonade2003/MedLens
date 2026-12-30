"""Assemble a small graded IR dev set. Scores are judgments of textual support only."""

from collections import Counter
from importlib.metadata import version

from medlens.llm import MODEL
from medlens.loading.base import read_json, require

from .files import CORPUS_SHA, OUT, corpus, hashes, records, rows, save, write
from .gateway import GLM, QWEN
from .review import render
from .smoke import smoke

REVIEW_FILES = ["blind_a.json", "blind_b.json", "blind_c.json"]
MATERIAL = [
    "candidates.jsonl",
    "screening.jsonl",
    "selection.json",
    "queries.jsonl",
    "plans.jsonl",
    "pool.jsonl",
    "similarity.jsonl",
    "primary.jsonl",
    "secondary.jsonl",
    *REVIEW_FILES,
    "decisions.json",
    f"calibration/{GLM}.jsonl",
    f"calibration/{QWEN}.jsonl",
]
EXPORT = ["annotations.jsonl", "beir/queries.jsonl", "beir/qrels/dev.tsv", "smoke.json", "review.html"]


def indexed(items):
    by_id = {}
    for r in items:
        key = (r["query_id"], r["chunk_id"])
        require(key not in by_id, f"Duplicate pair {key}")
        by_id[key] = r
    return by_id


def validate_grade(r, doc):
    grade = r["score"]
    quote = r["quote"]
    require(type(grade) is int and grade in (0, 1, 2), "Invalid grade")
    require(r["reason"].strip(), "Missing reason")
    if grade:
        require(quote.strip() and quote in doc.page_content, f"Unsupported quote for {doc.id}")
    else:
        require(quote == "", "Negative with an excerpt")


def reviews(docs):
    pool = indexed(records("pool.jsonl"))
    first = indexed(records("primary.jsonl"))
    second = indexed(records("secondary.jsonl"))
    require(first.keys() == pool.keys() and second.keys() <= pool.keys(), "Judgments outside pool")
    require(all(k in second for k, v in first.items() if v["score"]), "Unverified positive")
    seen = set()
    third = {}
    for path in REVIEW_FILES:
        for qid, positives in read_json(OUT / path).items():
            require(qid not in seen, "Overlapping reviews")
            seen.add(qid)
            for hit in positives:
                key = qid, hit["chunk_id"]
                require(key in pool and key not in third and hit["score"] > 0, f"Invalid review {key}")
                validate_grade(hit, docs[key[1]])
                third[key] = {**hit, "judge": "Codex"}
    require(seen == {k[0] for k in pool}, "Review coverage")
    all_votes = {}
    flags = set()
    for key, r in first.items():
        votes = {
            "qwen": r,
            "review": third.get(
                key,
                {"score": 0, "quote": "", "judge": "Codex", "reason": "复核未发现能够支持此题的原文。"},
            ),
        }
        if key in second:
            votes["glm"] = second[key]
        all_votes[key] = votes
        if len({v["score"] for v in votes.values()}) > 1 or any(
            v.get("quote_review") for v in votes.values()
        ):
            flags.add(key)
    return all_votes, flags


def adjudicate(votes, flags, choices, docs):
    decisions = indexed(choices)
    require(
        flags <= decisions.keys() <= votes.keys(),
        f"Outstanding decisions {sorted(flags - decisions.keys())}",
    )
    result = []
    for key, v in sorted(votes.items()):
        qid, cid = key
        if key in decisions:
            decision = decisions[key]
            use = decision["use"]
            winner = decision if use == "custom" else v[use]
            note = decision["note"].strip()
            require(note, "Missing adjudication rationale")
            judge = "Codex 复核定稿"
        else:
            use = "review" if v["review"]["score"] else "qwen"
            winner = v[use]
            note = "多方同分"
            judge = "Qwen + Codex" + (" + GLM" if "glm" in v else "")
        validate_grade(winner, docs[cid])
        result.append(
            {
                "query_id": qid,
                "chunk_id": cid,
                "score": winner["score"],
                "quote": winner["quote"],
                "reason": winner["reason"],
                "judge": judge,
                "evidence_from": use,
                "note": note,
                "votes": {k: item["score"] for k, item in v.items()},
            }
        )
    return result


def inspect():
    votes, flags = reviews(corpus())
    print("Items for explicit adjudication", len(flags))
    for key in sorted(flags):
        print("/".join(key), " ".join(f"{k}={v['score']} {v['reason']}" for k, v in votes[key].items()))


def assemble():
    docs = corpus()
    votes, flags = reviews(docs)
    result = adjudicate(votes, flags, read_json(OUT / "decisions.json"), docs)
    queries = records("queries.jsonl")
    questions = {q["id"]: q for q in queries}
    require(len(questions) == len(queries) == 20, "Expected 20 questions")
    plans = {r["query_id"]: r["plan"] for r in records("plans.jsonl")}
    require(plans.keys() == questions.keys(), "Invalid set of plans")
    pool = indexed(records("pool.jsonl"))
    for qid, q in questions.items():
        require(plans[qid]["original_query"] == q["question"], "Stale plan")
        require(pool[qid, q["seed_chunk_id"]]["provenance"].get("seed"), "Missing seed")
    for r in result:
        qid, cid = r["query_id"], r["chunk_id"]
        require(cid in docs and qid in questions, "Orphan label")
        if r["score"]:
            require(
                all(docs[cid].metadata.get(k) == v for k, v in plans[qid]["filters"].items()),
                "Source constraint",
            )
    return result, votes, flags, queries, plans


def grade_counts(result):
    count = Counter(r["score"] for r in result)
    return {str(grade): count[grade] for grade in range(3)}


def stats(result, votes, flags, queries, plans):
    checked = [v for v in votes.values() if "glm" in v]
    per_question = {
        q["id"]: grade_counts(r for r in result if r["query_id"] == q["id"]) for q in queries
    }
    calibration = {}
    for model in (QWEN, GLM):
        items = records(f"calibration/{model}.jsonl")
        calibration[model] = {
            "matched": sum(r["expected"] == r["score"] for r in items),
            "n": len(items),
        }
    return {
        "dataset": "MedLens retrieval pilot v1",
        "split": "dev",
        "labels": "AI-reviewed, incomplete pooled judgments",
        "corpus": {
            "file": "../../chunks/indexable.jsonl",
            "id": "id",
            "text": "page_content",
            "sha256": CORPUS_SHA,
            "chunks": 5786,
        },
        "models": {
            "generation": MODEL,
            "plans": MODEL,
            "screen": QWEN,
            "primary": QWEN,
            "audit": GLM,
            "review": "Codex",
        },
        "generation": {
            "deepeval": version("deepeval"),
            "candidates": len(records("candidates.jsonl")),
            "candidate_types": Counter(q["mode"] for q in records("candidates.jsonl")),
            "kept": len(queries),
            "modes": Counter(q["mode"] for q in queries),
            "seed_collections": Counter(q["collection"] for q in queries),
            "intent": Counter(q["intent"] for q in queries),
            "nearest_cosine_max": max(r["cosine"] for r in records("similarity.jsonl")),
        },
        "pool": {
            "depth": 15,
            "routes": ["raw_bm25", "raw_faiss", "opt_bm25", "opt_faiss"],
            "pairs": len(result),
            "unique_chunks": len({r["chunk_id"] for r in result}),
            "extras": Counter(
                r["provenance"]["extra_reason"]
                for r in records("pool.jsonl")
                if r["provenance"].get("extra")
            ),
            "scoped_queries": sum(bool(p["filters"]) for p in plans.values()),
            "fallback": {
                qid: p["fallback_reason"] for qid, p in plans.items() if p["mode"] != "structured"
            },
        },
        "qa": {
            "calibration": calibration,
            "primary": grade_counts(records("primary.jsonl")),
            "glm_checked": len(checked),
            "glm_same_grade": sum(v["glm"]["score"] == v["qwen"]["score"] for v in checked),
            "reviewed": len(votes),
            "explicit_review_required": len(flags),
            "decisions": len(read_json(OUT / "decisions.json")),
            "same_grade_codex_qwen": sum(
                v["qwen"]["score"] == v["review"]["score"] for v in votes.values()
            ),
        },
        "final": {
            "grades": grade_counts(result),
            "per_question": per_question,
            "direct_questions": sum(v["2"] > 0 for v in per_question.values()),
            "multiple_direct": sum(v["2"] >= 2 for v in per_question.values()),
            "verified_quotes": sum(bool(r["quote"]) for r in result),
        },
    }


def as_tsv(result):
    return "query-id\tcorpus-id\tscore\n" + "".join(
        f"{r['query_id']}\t{r['chunk_id']}\t{r['score']}\n" for r in result
    )


def build(*, check=False):
    result, votes, flags, queries, plans = assemble()
    public = [{"_id": q["id"], "text": q["question"]} for q in queries]
    tsv = as_tsv(result)
    if check:
        require(
            records("annotations.jsonl") == result and records("beir/queries.jsonl") == public,
            "Label or query drift",
        )
        require((OUT / "beir/qrels/dev.tsv").read_text(encoding="utf8") == tsv, "Grade drift")
        require(read_json(OUT / "smoke.json") == smoke(OUT), "Smoke test drift")
    else:
        rows(OUT / "annotations.jsonl", result)
        rows(OUT / "beir/queries.jsonl", public)
        write(OUT / "beir/qrels/dev.tsv", tsv)
        save(OUT / "smoke.json", smoke(OUT))
        render(OUT)
    manifest = stats(result, votes, flags, queries, plans)
    manifest["sha256"] = hashes([OUT / file for file in MATERIAL + EXPORT])
    if check:
        require(manifest == read_json(OUT / "manifest.json"), "Manifest drift")
    else:
        save(OUT / "manifest.json", manifest)
    print("OK", len(queries), "questions", len(result), "judgments", grade_counts(result))
