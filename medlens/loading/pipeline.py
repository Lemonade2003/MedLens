"""One offline source pass. No text splitter, network client, vectorizer or index."""

import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path
from uuid import uuid4

from langchain_core.document_loaders import BaseLoader

from .base import INPUT, NAMES, OUTPUT, Inventory, checksum, encode, jsonl, read_json, require
from .manuals import ManualLoader
from .structured import CuratedLoader, HealthLoader
from .web import WebLoader


class CorpusLoader(BaseLoader):
    """Stream the six families. A new pass builds fresh audit data."""

    def __init__(self, root=INPUT):
        self.root = Path(root)

    def lazy_load(self):
        inv = self.inv = Inventory(self.root)
        seen = set()
        mapping = {"china_pdf": ManualLoader, "health3": HealthLoader, "ai_curated": CuratedLoader}
        for g in NAMES:
            parser = mapping[g](inv) if g in mapping else WebLoader(inv, g)
            covered = set()
            for d in parser.lazy_load():
                m = d.metadata
                require(d.id and d.id not in seen and m["collection"] == g, d.id)
                require(not m["is_translation"] and m["path"].startswith(g + "/"), d.id)
                seen.add(d.id)
                covered.add(m["doc_id"])
                yield d
            if g != "ai_curated":
                require(covered == {r["doc_id"] for r in inv.groups[g]}, g + " incomplete")
            require(covered, "empty collection " + g)


def write_lines(path, rows):
    with path.open("w", encoding="utf8", newline="\n") as f:
        for r in rows:
            f.write(encode(r) + "\n")


def stats(rows):
    def counts(key):
        return dict(Counter(d["metadata"][key] for d in rows))

    return {
        "sources": len({d["metadata"]["doc_id"] for d in rows}),
        "files": len({d["metadata"]["path"] for d in rows}),
        "documents": len(rows),
        "chars": sum(len(d["page_content"]) for d in rows),
        "flagged": sum(bool(d["metadata"]["review_flags"]) for d in rows),
        "flags": dict(Counter(f for d in rows for f in d["metadata"]["review_flags"])),
        "web_tables": sum(len(d["metadata"].get("tables", [])) for d in rows),
        "kinds": counts("kind"),
        "parsers": counts("parser"),
        "languages": counts("language"),
    }


def input_files(inv):
    root = inv.root
    # Track exactly what contributes to the current corpus, excluding machine translations.
    fixed = [
        "sources.jsonl",
        "health3/manifest.jsonl",
        "health3/unit_review.jsonl",
        "ai_curated/status.jsonl",
        "ai_curated/corrections.json",
        "../terminology/synonyms/concepts.jsonl",
    ]
    fixed.extend(
        p.relative_to(root).as_posix() for p in sorted((root / "ai_curated/raw").glob("*.json"))
    )
    return {**inv.hashes, **{f: checksum(root / f) for f in fixed}}


def csv_value(s):
    text = str(s)
    return "'" + text if text.lstrip().startswith(("=", "+", "-", "@")) else text


def inventory(dest, rows, only_flags):
    with dest.open("w", encoding="utf-8-sig", newline="") as out:
        w = csv.writer(out)
        keys = [
            "collection",
            "doc_id",
            "kind",
            "title",
            "heading",
            "locator",
            "path",
            "source_url",
            "parser",
        ]
        w.writerow(["id", *keys, "characters", "flags", "text_sha256"])
        for d in rows:
            m = d["metadata"]
            if only_flags and not m["review_flags"]:
                continue
            w.writerow(
                [
                    d["id"],
                    *(csv_value(m.get(k) or "") for k in keys),
                    len(d["page_content"]),
                    "|".join(m["review_flags"]),
                    m["text_sha256"],
                ]
            )


def build(out):
    loader = CorpusLoader()
    rows = []
    for d in loader.lazy_load():
        rows.append({"id": d.id, "page_content": d.page_content, "metadata": d.metadata})
    inv = loader.inv
    grouped = {g: [d for d in rows if d["metadata"]["collection"] == g] for g in NAMES}
    fields = [r for d in grouped["ai_curated"] for r in d["metadata"]["evidence_refs"]]
    health = [d["metadata"] for d in grouped["health3"]]
    totals = stats(rows)
    totals.update(
        schema=1,
        collections={g: {"label": NAMES[g], **stats(items)} for g, items in grouped.items()},
        original_sources=len(inv.seen),
        original_files=len({r["path"] for a in inv.groups.values() for r in a}),
        pdf={
            "pages": len(inv.pages),
            "tables": len(inv.pdf_tables),
            "status": dict(Counter(p["status"] for p in inv.pages)),
            "issues": dict(
                Counter(
                    x["reason"]
                    for x in inv.issues
                    if x["source"] in {r["doc_id"] for r in inv.groups["china_pdf"]}
                )
            ),
        },
        ai={
            "fields": len(fields),
            "revised": sum(x["corrected"] for x in fields),
            "concepts": len({d["metadata"]["concept_id"] for d in grouped["ai_curated"]}),
        },
        health={
            "units": sum(len(m["units_rows"]) for m in health),
            "ranges": sum(len(m["ranges_rows"]) for m in health),
            "unit_checks": sum(len(m["unit_review_rows"]) for m in health),
            "no_ranges": sum(not m["ranges_rows"] for m in health),
        },
    )
    write_lines(out / "documents.jsonl", rows)
    write_lines(out / "pdf-pages.jsonl", inv.pages)
    write_lines(out / "pdf-tables.jsonl", inv.pdf_tables)
    write_lines(out / "issues.jsonl", inv.issues)
    inventory(out / "inventory.csv", rows, False)
    inventory(out / "review.csv", rows, True)
    totals["input_sha256"] = input_files(inv)
    totals["output_sha256"] = {p.name: checksum(p) for p in out.iterdir() if p.is_file()}
    (out / "summary.json").write_bytes(
        (json.dumps(totals, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode()
    )
    return totals


def render(src, out):
    from .viewer import html

    summary = read_json(src / "summary.json")
    for name, digest in summary["output_sha256"].items():
        require(checksum(src / name) == digest, "Stale data: " + name)
    page = html(summary, list(jsonl(src / "documents.jsonl")), list(jsonl(src / "issues.jsonl")))
    (out / "index.html").write_bytes(page.encode("utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--view", action="store_true", help="Regenerate only the offline HTML viewer")
    group.add_argument(
        "--check", action="store_true", help="Rebuild and compare all outputs without replacing any"
    )
    group.add_argument("--data-only", action="store_true", help="Build JSONL and CSV only")
    args = parser.parse_args()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    # On Windows mkdtemp creates a private ACL which follows renamed files.
    # A regular unique sibling inherits the same permissions as the output folder.
    stage = OUTPUT.parent / (".medlens-load-" + uuid4().hex)
    stage.mkdir()
    try:
        if args.view:
            totals = read_json(OUTPUT / "summary.json")
            render(OUTPUT, stage)
        else:
            totals = build(stage)
            if not args.data_only:
                render(stage, stage)
        if args.check:
            diff = [
                p.name
                for p in stage.iterdir()
                if not (OUTPUT / p.name).is_file() or checksum(p) != checksum(OUTPUT / p.name)
            ]
            require(not diff, ("Changed outputs", diff))
            print("Reproducible outputs verified")
        else:
            OUTPUT.mkdir(exist_ok=True)
            for p in sorted(stage.iterdir(), key=lambda p: p.name == "summary.json"):
                os.replace(p, OUTPUT / p.name)
        print({g: v["documents"] for g, v in totals["collections"].items()})
        print("Total", totals["documents"], "flags on", totals["flagged"], "documents")
    finally:
        for part in stage.iterdir():
            if part.is_file():
                part.unlink()
        stage.rmdir()
