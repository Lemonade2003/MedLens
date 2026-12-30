"""Build offline chunks from the cleaned JSONL snapshot."""

import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path
from uuid import uuid4

from langchain_core.documents import Document

from medlens.loading.base import (
    DATA,
    NAMES,
    checksum,
    encode,
    jsonl,
    read_json,
    require,
)
from medlens.loading.base import OUTPUT as LOADED
from medlens.loading.pipeline import csv_value

from .selection import export_candidates
from .splitter import Chunker
from .text import DIGEST, LIMIT, OVERLAP, join, prefix

CLEANED = DATA / "cleaned"
OUTPUT = DATA / "chunks"


def describe(rows):
    children = [r for d in rows for r in d["parts"]]
    sizes = sorted(c["n"] for c in children)
    return {
        "parents": len(rows),
        "intact": sum(len(d["parts"]) == 1 for d in rows),
        "split": sum(len(d["parts"]) > 1 for d in rows),
        "chunks": len(children),
        "min": sizes[0],
        "p50": sizes[round(0.5 * (len(sizes) - 1))],
        "p95": sizes[round(0.95 * (len(sizes) - 1))],
        "max": sizes[-1],
        "modes": dict(Counter(c["mode"] for c in children)),
        "source_characters": sum(len(d["body"]) for d in rows),
        "chunks_with_overlap": sum(c["ov"] > 0 for c in children),
        "max_overlap": max(c["ov"] for c in children),
        "length_bins": [
            sum(a < c["n"] <= b for c in children)
            for a, b in [(0, 64), (64, 128), (128, 256), (256, 384), (384, 512)]
        ],
    }


def build(out, source=CLEANED):
    engine = Chunker()
    path = source / "documents.jsonl"
    upstream = read_json(source / "summary.json")
    require(
        upstream["input_sha256"] == checksum(LOADED / "documents.jsonl"),
        "Loaded inputs changed. Run clean first.",
    )
    digest = checksum(path)
    require(
        digest == upstream["output_sha256"][path.name],
        "Loaded snapshot mismatch",
    )
    parents = []
    seen = set()
    ids = set()
    with (
        (out / "chunks.jsonl").open("w", encoding="utf8", newline="\n") as dest,
        (out / "inventory.csv").open("w", encoding="utf-8-sig", newline="") as report,
    ):
        writer = csv.writer(report)
        writer.writerow(
            [
                "chunk_id",
                "parent_id",
                "collection",
                "source_id",
                "heading",
                "locator",
                "strategy",
                "tokens",
                "overlap_tokens",
                "start_char",
                "end_char",
                "table",
                "row_start",
                "row_end",
                "flags",
            ]
        )
        for row in jsonl(path):
            doc = Document(**row)
            m = doc.metadata
            require(doc.id not in seen, "Duplicate parent")
            seen.add(doc.id)
            parts = engine.split(doc)
            packed = []
            for child in parts:
                require(child.id not in ids, "Duplicate child")
                ids.add(child.id)
                v = child.metadata
                dest.write(
                    encode({"id": child.id, "page_content": child.page_content, "metadata": v}) + "\n"
                )
                writer.writerow(
                    [
                        csv_value(x)
                        for x in [
                            child.id,
                            doc.id,
                            m["collection"],
                            m["doc_id"],
                            m["heading"],
                            m["locator"],
                            v["chunk_strategy"],
                            v["token_count"],
                            v["overlap_tokens"],
                            v["start_char"],
                            v["end_char"],
                            v.get("table_number", m.get("table", "")),
                            v.get("row_start", m.get("row", "")),
                            v.get("row_end", m.get("row", "")),
                            "|".join(m["review_flags"]),
                        ]
                    ]
                )
                packed.append(
                    {
                        "a": v["start_char"],
                        "b": v["end_char"],
                        "n": v["token_count"],
                        "header": v["context_header"],
                        "mode": v["chunk_strategy"],
                        "ov": v["overlap_tokens"],
                        "table": v.get("table_number", m.get("table")),
                        "r1": v.get("row_start", m.get("row")),
                        "r2": v.get("row_end", m.get("row")),
                        "layout": v.get("row_layout"),
                    }
                )
            parents.append(
                {
                    "id": doc.id,
                    "g": m["collection"],
                    "title": m["title"],
                    "heading": m["heading"],
                    "locator": m["locator"],
                    "body": doc.page_content,
                    "flags": m["review_flags"],
                    "parts": packed,
                    "before": engine.budget.count(join(prefix(m), doc.page_content)),
                }
            )
    require(len(parents) == upstream["documents"], "Missing parents")
    result = describe(parents)
    result.update(
        limit=LIMIT,
        overlap_target=OVERLAP,
        special_tokens=engine.budget.special,
        input_sha256=digest,
        tokenizer_sha256=DIGEST,
        collections={
            g: {"label": label, **describe([r for r in parents if r["g"] == g])}
            for g, label in NAMES.items()
        },
    )
    require(result["intact"] == sum(d["before"] <= LIMIT for d in parents), "Unexpected splitting")
    result["candidate_audit"] = export_candidates(out)
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    require(template.count("__DATA__") == 1, "Missing viewer template slot")
    payload = encode({"stats": result, "rows": parents, "order": list(NAMES)}).replace("<", r"\u003c")
    (out / "index.html").write_bytes(template.replace("__DATA__", payload).encode())
    result["output_sha256"] = {x.name: checksum(x) for x in out.iterdir()}
    (out / "summary.json").write_bytes(
        (json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()
    )
    return result


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument(
        "--check", action="store_true", help="Compare an independent rebuild to the saved files"
    )
    check = args.parse_args().check
    stage = OUTPUT.parent / (".chunk-" + uuid4().hex)
    stage.mkdir()
    try:
        stats = build(stage)
        if check:
            changed = [
                x.name
                for x in stage.iterdir()
                if not (OUTPUT / x.name).is_file() or checksum(OUTPUT / x.name) != checksum(x)
            ]
            require(not changed, ("Non-reproducible outputs", changed))
            print("Verified all chunk outputs")
        else:
            OUTPUT.mkdir(exist_ok=True)
            for item in sorted(stage.iterdir(), key=lambda f: f.name == "summary.json"):
                os.replace(item, OUTPUT / item.name)
        print(
            {
                k: v
                for k, v in stats.items()
                if k not in ("collections", "output_sha256", "input_sha256", "tokenizer_sha256")
            }
        )
    finally:
        for file in stage.iterdir():
            if file.is_file():
                file.unlink()
        stage.rmdir()
