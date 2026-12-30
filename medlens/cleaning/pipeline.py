"""Clean only the loaded snapshot, then rebuild the canonical downstream chunks locally."""

import argparse
import csv
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from uuid import uuid4

from langchain_core.documents import Document

from medlens.chunking.pipeline import OUTPUT as CHUNKS
from medlens.chunking.pipeline import build as chunk
from medlens.loading.base import (
    DATA,
    NAMES,
    checksum,
    encode,
    jsonl,
    read_json,
    require,
    sha,
)
from medlens.loading.base import OUTPUT as LOADED
from medlens.loading.pipeline import csv_value, write_lines

from .core import KnowledgeCleaner

BASELINE = DATA / "baseline_chunks"
CLEAN = DATA / "cleaned"
PATTERNS = {
    "contact_terms": r"电话|联系方式|热线|传真|咨询方式|联络方式|联系电话|[0-9]{3,4}[-－][0-9]{7,8}",
    "contact": r"咨询电话|联络方式|联系电话|联系方式|热线电话|预约电话|传真[：:]|[0-9]{3,4}[-－][0-9]{7,8}|[\w.+-]+@[\w.-]+\.[a-z]{2,}",
    "footer": r"【返回目录】",
    "admin_columns": r"收费（元）|出报告时间|报告时限|实验室所在位置|开放时间",
    "navigation": r"Learn more about laboratory tests, references? ranges|^Top$|Return to your place in the text",
    "doc_control": r"SSYLJZX-LAB-SNM|文件控制状态|文件持有人|^目\s*录\s*$|受控状态",
}


def snapshot(rows):
    texts = [d["page_content"] for d in rows]
    content_counts = Counter(texts)
    hits = {
        k: sum(bool(rx.search(t)) for t in texts)
        for k, rx in ((k, re.compile(rx, re.IGNORECASE | re.MULTILINE)) for k, rx in PATTERNS.items())
    }
    return {
        "chunks": len(rows),
        "tokens": sum(d["metadata"]["token_count"] for d in rows),
        "extra_identical_texts": len(rows) - len(content_counts),
        "hits": hits,
        "sources": dict(Counter(d["metadata"]["collection"] for d in rows)),
    }


def duplicates(stage, before, after):
    result = {}
    with (stage / "duplicates.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["snapshot", "body_sha256", "count", "distinct_titles", "parent_ids"])
        for label, docs in [("before", before), ("after", after)]:
            groups = defaultdict(list)
            for d in docs:
                groups[sha(d.page_content.encode())].append(d)
            repeated = [g for g in groups.values() if len(g) > 1]
            result[label] = {"groups": len(repeated), "extra": sum(len(g) - 1 for g in repeated)}
            for digest, items in groups.items():
                if len(items) > 1:
                    w.writerow(
                        [
                            label,
                            digest,
                            len(items),
                            len({d.metadata["title"] for d in items}),
                            "|".join(d.id for d in items),
                        ]
                    )
    return result


def counts(records):
    cnt = Counter(r["status"] for r in records)
    return {k: cnt[k] for k in ("keep", "cleaned", "exclude", "review")}


def report(path, data):
    (path / "summary.json").write_bytes(
        (json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
    )


def build(stage, out):
    digest = checksum(LOADED / "documents.jsonl")
    base = read_json(BASELINE / "summary.json")
    require(
        read_json(LOADED / "summary.json")["output_sha256"]["documents.jsonl"] == digest,
        "Raw hash mismatch",
    )
    require(
        checksum(BASELINE / "chunks.jsonl") == base["output_sha256"]["chunks.jsonl"], "Baseline altered"
    )
    raw = [Document(**x) for x in jsonl(LOADED / "documents.jsonl")]
    clean = KnowledgeCleaner()
    docs = clean.transform_documents(raw)
    audit = clean.audit
    require(len(raw) == len(audit) == len({r["id"] for r in audit}), "Incomplete audit")
    require(len(docs) == sum(r["status"] in ("keep", "cleaned") for r in audit), "Invalid partition")
    write_lines(
        stage / "documents.jsonl",
        ({"id": d.id, "page_content": d.page_content, "metadata": d.metadata} for d in docs),
    )
    write_lines(stage / "audit.jsonl", audit)
    # Separate source pointers from the cleaned documents; no raw phone copy in the usable corpus.
    for category in ("exclude", "review", "name_only", "all"):
        with (stage / (category + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "id",
                    "collection",
                    "document_type",
                    "decision",
                    "title",
                    "locator",
                    "reasons",
                    "before",
                    "after",
                ]
            )
            for r in audit:
                if category not in ("all", r["status"]) and category not in r["reasons"]:
                    continue
                w.writerow(
                    [
                        csv_value(v)
                        for v in (
                            r["id"],
                            r["collection"],
                            r["role"],
                            r["status"],
                            r["title"],
                            r["locator"],
                            "|".join(r["reasons"]),
                            r["before"],
                            r["after"],
                        )
                    ]
                )
    stats = {
        "input_sha256": digest,
        "baseline_matches_input": base["input_sha256"] == digest,
        "loaded": len(raw),
        "documents": len(docs),
        "decisions": counts(audit),
        "collections": {
            k: {"label": label, **counts([r for r in audit if r["collection"] == k])}
            for k, label in NAMES.items()
        },
        "reasons": dict(Counter(x for r in audit for x in r["reasons"])),
        "footer_pages": len(clean.positions),
        "patterns": PATTERNS,
        "body_duplicates": duplicates(stage, raw, docs),
        "output_sha256": {p.name: checksum(p) for p in stage.iterdir()},
    }
    report(stage, stats)
    chunk_stats = chunk(out, stage)
    stats.update(
        before=snapshot(list(jsonl(BASELINE / "chunks.jsonl"))),
        after=snapshot(list(jsonl(out / "chunks.jsonl"))),
        candidate_audit=chunk_stats["candidate_audit"],
        eligible=snapshot(list(jsonl(out / "indexable.jsonl"))),
    )
    require(stats["after"]["chunks"] == chunk_stats["chunks"], "Unexpected chunk count")
    stats["baseline_sha256"] = base["output_sha256"]["chunks.jsonl"]
    require(stats["eligible"]["chunks"] > 0, "Empty corpus")
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    require(template.count("__DATA__") == 1, "Missing viewer slot")
    display = [
        {**r, "body": d.page_content, "heading": d.metadata["heading"]}
        for r, d in zip(audit, raw)
        if r["status"] != "keep"
    ]
    payload = encode({"stats": stats, "rows": display}).replace("<", r"\u003c")
    (stage / "index.html").write_bytes(template.replace("__DATA__", payload).encode())
    stats["output_sha256"]["index.html"] = checksum(stage / "index.html")
    report(stage, stats)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Rebuild and compare without replacing existing outputs"
    )
    check = parser.parse_args().check
    tmp = DATA / (".clean-" + uuid4().hex)
    pair = [(tmp / "cleaned", CLEAN), (tmp / "chunks", CHUNKS)]
    for stage, _ in pair:
        stage.mkdir(parents=True)
    try:
        stats = build(pair[0][0], pair[1][0])
        if check:
            changes = [
                f.name
                for stage, target in pair
                for f in stage.iterdir()
                if not (target / f.name).is_file() or checksum(f) != checksum(target / f.name)
            ]
            require(not changes, ("Failed reproducibility", changes))
            print("Reproduced both clean and chunk stages.")
        else:
            for stage, target in pair:
                target.mkdir(exist_ok=True)
                for file in sorted(stage.iterdir(), key=lambda f: f.name == "summary.json"):
                    os.replace(file, target / file.name)
        print({k: stats[k] for k in ("decisions", "reasons", "candidate_audit", "after")})
    finally:
        for stage, _ in pair:
            for f in stage.iterdir():
                if f.is_file():
                    f.unlink()
            stage.rmdir()
        tmp.rmdir()
