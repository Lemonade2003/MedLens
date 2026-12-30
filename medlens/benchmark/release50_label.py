"""Pool all four B routes and independent additions. Judge without routes or ranks."""

import argparse
from collections import Counter

from medlens.loading.base import checksum, encode, jsonl, read_json, require, sha

from .files import corpus, rows, save
from .gateway import QWEN, ask, parallel
from .grade2 import GUIDE, decode
from .judging import _batches
from .pooling import _extras, _normalize
from .release50_run import CARDS, PLANS, ROOT, locked

PACKET = ROOT / "work" / "blind.jsonl"
POOL = ROOT / "pool.jsonl"
FIRST = ROOT / "primary.jsonl"


def prepare():
    require(checksum(CARDS) == read_json(ROOT / "protocol.json")["cards"], "Cards changed")
    docs = corpus()
    normalized = [
        (doc, _normalize(doc.metadata["context_header"]), _normalize(doc.page_content))
        for doc in docs.values()
    ]
    pools, packet = [], []
    for plan, card, item in zip(jsonl(PLANS), read_json(CARDS), locked(), strict=True):
        q = card["id"]
        require(plan["id"] == item["id"] == q and item["text"] == card["text"], "Wrong question")
        pool = {d["id"]: "retrieved" for hits in item["runs"].values() for d in hits}
        pool.setdefault(card["seed"], "seed_only")
        entities = [e["original"] for e in plan["plan"]["entities"]]
        seed = docs[card["seed"]]
        words = entities or [seed.metadata["title"]]
        for cid, detail in _extras(words, seed, item["filters"], normalized, pool):
            pool[cid] = detail["extra_reason"]
        passages = []
        for i, cid in enumerate(sorted(pool, key=lambda c: sha(encode([q, c]).encode())), 1):
            doc = docs[cid]
            pools.append({"query_id": q, "no": i, "chunk_id": cid, "origin": pool[cid]})
            passages.append(
                {
                    "no": i,
                    "source": doc.metadata["organization"],
                    "collection": doc.metadata["collection"],
                    "text": doc.page_content,
                }
            )
        packet.append(
            {"id": q, "question": card["text"], "criteria": card["criteria"], "passages": passages}
        )
    rows(POOL, pools)
    rows(PACKET, packet)
    save(
        ROOT / "pool_lock.json",
        {"lock": checksum(ROOT / "lock.json"), "pool": checksum(POOL), "packet": checksum(PACKET)},
    )
    print("Ready for blind review", len(pools), Counter(r["origin"] for r in pools))


def review_inputs():
    require(
        read_json(ROOT / "pool_lock.json")
        == {"lock": checksum(ROOT / "lock.json"), "pool": checksum(POOL), "packet": checksum(PACKET)},
        "Judgment packet changed",
    )
    return list(jsonl(PACKET))


def primary():
    docs = corpus()
    keys = {(p["query_id"], p["no"]): p["chunk_id"] for p in jsonl(POOL)}

    def judge(job):
        q, part = job
        passages = [docs[keys[q["id"], p["no"]]] for p in part]
        entries = [[i, d.metadata["organization"], d.page_content] for i, d in enumerate(passages, 1)]
        payload = encode({"question": q["question"], "criteria": q["criteria"], "passages": entries})
        try:
            votes = ask(
                QWEN,
                GUIDE,
                payload,
                lambda x: decode(x, passages, QWEN),
                stage="blind_primary",
                tokens=4096,
                retries=3,
                cache_root=ROOT,
            )
        except RuntimeError as exc:
            if len(part) <= 2 or not any(s in str(exc) for s in ["'stop'", "'length'"]):
                raise
            n = len(part) // 2
            return judge((q, part[:n])) + judge((q, part[n:]))
        return [dict(query_id=q["id"], no=p["no"], **v) for p, v in zip(part, votes, strict=True)]

    jobs = [(q, part) for q in review_inputs() for part in _batches(q["passages"], size=12)]
    result = [v for batch in parallel(jobs, judge, workers=4) for v in batch]
    require(len(result) == len(keys), "Incomplete primary labels")
    rows(FIRST, result)
    print("Primary", Counter(r["score"] for r in result))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["pool", "primary"])
    cli.add_argument("--online", action="store_true")
    args = cli.parse_args()
    require(not (ROOT / "manifest.json").exists(), "Preserve published labels")
    if args.stage == "primary" and not args.online:
        cli.error("primary needs --online to grade public knowledge passages with API")
    (prepare if args.stage == "pool" else primary)()
