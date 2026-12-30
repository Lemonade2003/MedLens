"""Check exported BEIR judgments against pooled ranks, without retrieving or scoring."""

import argparse
import csv
import json
from pathlib import Path

from medlens.loading.base import jsonl, require

ROUTES = ("raw_bm25", "raw_faiss", "opt_bm25", "opt_faiss")


def _valid_id(value):
    return isinstance(value, str) and bool(value) and not any(c.isspace() for c in value)


def _query_ids(path):
    ids = set()
    for row in jsonl(path):
        require(isinstance(row, dict) and set(row) == {"_id", "text"}, "Invalid BEIR query fields")
        qid = row["_id"]
        require(_valid_id(qid) and qid not in ids, f"Invalid or duplicate query ID: {qid}")
        require(isinstance(row["text"], str) and row["text"].strip(), f"Empty question: {qid}")
        ids.add(qid)
    require(ids, "No BEIR queries")
    return ids


def _judgments(path, ids):
    pairs = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, delimiter="\t")
        require(next(rows, None) == ["query-id", "corpus-id", "score"], "Invalid qrels TSV header")
        for line, row in enumerate(rows, 2):
            require(len(row) == 3, f"Invalid qrels row {line}")
            qid, cid, score = row
            require(qid in ids and _valid_id(cid), f"Invalid qrels IDs at row {line}")
            require(score in {"0", "1", "2"}, f"Invalid qrels grade at row {line}")
            require((qid, cid) not in pairs, f"Duplicate qrels pair: {qid}/{cid}")
            # A recorded zero is a judgment. Missing pairs must never be treated as zero.
            pairs.add((qid, cid))
    return pairs


def _runs(path, ids):
    pairs = set()
    runs = {route: {qid: {} for qid in ids} for route in ROUTES}
    for item in jsonl(path):
        require(isinstance(item, dict), "Invalid pool row")
        qid, cid = item.get("query_id"), item.get("chunk_id")
        require(_valid_id(qid) and qid in ids and _valid_id(cid), f"Invalid pool IDs: {qid}/{cid}")
        require((qid, cid) not in pairs, f"Duplicate pool pair: {qid}/{cid}")
        pairs.add((qid, cid))
        origin = item.get("provenance")
        require(isinstance(origin, dict), f"Missing provenance: {qid}/{cid}")
        require(
            any(r in origin for r in ROUTES)
            or origin.get("seed") is True
            or origin.get("extra") is True,
            f"Unknown pool origin: {qid}/{cid}",
        )
        for route in ROUTES:
            if route not in origin:
                continue
            rank = origin[route]
            positions = runs[route][qid]
            require(type(rank) is int and rank > 0, f"Invalid rank: {route}/{qid}/{cid}")
            require(rank not in positions, f"Duplicate rank: {route}/{qid}/{rank}")
            positions[rank] = cid
    require({qid for qid, _ in pairs} == ids, "Queries missing from pool")
    return pairs, runs


def _coverage(route, by_query, judgments):
    # Preserve one list for every query, even for empty or short routes. Pool file order is arbitrary.
    lists = {}
    for qid, positions in by_query.items():
        ranks = sorted(positions)
        require(ranks == list(range(1, len(ranks) + 1)), f"Rank gap: {route}/{qid}")
        lists[qid] = [positions[rank] for rank in ranks]

    summary = {}
    for cutoff in (5, 10):
        hits = [(qid, cid) for qid, docs in lists.items() for cid in docs[:cutoff]]
        judged = sum(pair in judgments for pair in hits)
        require(judged == len(hits), f"Unjudged result: {route}@{cutoff}")
        summary[f"@{cutoff}"] = {
            "queries_with_hits": sum(bool(docs) for docs in lists.values()),
            "ranked": len(hits),
            "judged": judged,
        }
    return summary


def smoke(folder: Path) -> dict:
    """Read only the three exported files and verify pair coverage and rank continuity."""
    ids = _query_ids(folder / "beir/queries.jsonl")
    judgments = _judgments(folder / "beir/qrels/dev.tsv", ids)
    pairs, runs = _runs(folder / "pool.jsonl", ids)
    routes = {route: _coverage(route, run, judgments) for route, run in runs.items()}
    require(pairs == judgments, "Pool and qrels pairs differ outside the checked ranks")
    return {"queries": len(ids), "pool_pairs": len(pairs), "qrels": len(judgments), "routes": routes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(smoke(parser.parse_args().folder), ensure_ascii=False, indent=2))
