"""Blind supplemental judgments. Only new query/chunk pairs enter the review packet."""

import argparse
from collections import Counter

from medlens.loading.base import encode, jsonl, read_json, require, sha

from .cross_run import frozen
from .cross_translate import ROOT
from .files import corpus, rows
from .gateway import QWEN, ask, parallel
from .grade2 import GUIDE, decode
from .judging import _batches
from .rank_run import checked

PACKET = ROOT / "work" / "unjudged.jsonl"
FIRST = ROOT / "primary.jsonl"
OUTPUT = ROOT / "additions.jsonl"


def key(x):
    return x["query_id"], x["chunk_id"]


def packet():
    visible = set()
    for r in frozen():
        for arm in r["arms"].values():
            for route in arm["runs"].values():
                visible.update((r["id"], d["id"]) for d in route)
    known = {key(r) for r in jsonl(checked("reviewed.jsonl"))}
    docs = corpus()
    items = []
    for q in jsonl(checked("queries.jsonl")):
        qid = q["id"]
        ids = sorted(
            [c for i, c in visible - known if i == qid],
            key=lambda c: sha(encode(["blind", qid, c]).encode()),
        )
        if ids:
            passages = [
                {
                    "id": i,
                    "chunk_id": c,
                    "source": docs[c].metadata["organization"],
                    "text": docs[c].page_content,
                }
                for i, c in enumerate(ids, 1)
            ]
            items.append(
                {
                    "query_id": qid,
                    "question": q["question"],
                    "criteria": q["criteria"],
                    "passages": passages,
                }
            )
    require(sum(len(x["passages"]) for x in items) == len(visible - known), "Missing review items")
    return items


def prepare():
    items = packet()
    rows(PACKET, items)
    print(
        "Unjudged",
        sum(len(x["passages"]) for x in items),
        {x["query_id"]: len(x["passages"]) for x in items},
    )


def primary():
    docs = corpus()

    def judge(job):
        q, batch = job
        passages = [docs[c] for c in batch]
        entries = [[i, d.metadata["organization"], d.page_content] for i, d in enumerate(passages, 1)]
        content = encode({"question": q["question"], "criteria": q["criteria"], "passages": entries})
        result = ask(
            QWEN,
            GUIDE,
            content,
            lambda x: decode(x, passages, QWEN),
            stage="cross_grade",
            tokens=4096,
            cache_root=ROOT,
        )
        return [dict(query_id=q["query_id"], **r) for r in result]

    jobs = [(q, b) for q in packet() for b in _batches([p["chunk_id"] for p in q["passages"]], size=12)]
    values = [r for group in parallel(jobs, judge, workers=4) for r in group]
    rows(FIRST, values)
    print("First", Counter(r["score"] for r in values))


def merge(check=False):
    items = packet()
    require(items == list(jsonl(PACKET)), "Review packet changed")
    first = list(jsonl(FIRST))
    votes = {key(r): r for r in first}
    review = {}
    for name in ("a", "b", "c"):
        for q, block in read_json(ROOT / f"blind_{name}.json").items():
            require(q not in review, "Duplicate review")
            review[q] = block
    require(set(review) == {q["query_id"] for q in items}, "Missing review")
    choices = read_json(ROOT / "decisions.json")
    needed = set()
    labels = []
    for q in items:
        qid = q["query_id"]
        band = review[qid]
        require(set(band) <= {str(p["id"]) for p in q["passages"]}, "Unknown row ID")
        for p in q["passages"]:
            ref = qid + "/" + str(p["id"])
            k = qid, p["chunk_id"]
            r = votes[k]
            blind = band.get(str(p["id"]), [0, "没有提供该题所需的证据。", ""])
            if blind[0] != r["score"] or r["quote_review"]:
                needed.add(ref)
            if ref in choices:
                grade, why, quote = choices[ref]
            else:
                grade, why, quote = blind
            require(
                grade in (0, 1, 2) and why.strip() and bool(quote) == bool(grade) and quote in p["text"],
                "Invalid judgment " + ref,
            )
            labels.append(
                {
                    "query_id": qid,
                    "chunk_id": p["chunk_id"],
                    "score": grade,
                    "reason": why,
                    "quote": quote,
                    "qwen": r["score"],
                    "review": blind[0],
                    "adjudicated": ref in choices,
                }
            )
    require(needed <= choices.keys(), f"Unresolved: {sorted(needed - choices.keys())}")
    require(len(first) == len(votes) == len(labels), "Mismatched votes")
    require(
        choices.keys() <= {q["query_id"] + "/" + str(p["id"]) for q in items for p in q["passages"]},
        "Invalid decision",
    )
    if check:
        require(list(jsonl(OUTPUT)) == labels, "Decision drift")
    else:
        rows(OUTPUT, labels)
    print("Additional", len(labels), Counter(r["score"] for r in labels), "flags", len(needed))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("prepare", "primary", "merge", "check"))
    cli.add_argument("--online", action="store_true")
    args = cli.parse_args()
    if args.stage == "primary" and not args.online:
        cli.error("Use --online to allow API for new public evidence")
    {"prepare": prepare, "primary": primary, "merge": merge, "check": lambda: merge(True)}[args.stage]()
