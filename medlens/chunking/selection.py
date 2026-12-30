"""Only fully identical embedding inputs are candidates for collapsing, never raw body alone."""

import csv
from collections import Counter, defaultdict

from medlens.loading.base import encode, jsonl, require, sha


def export_candidates(out):
    groups = defaultdict(list)
    rows = list(jsonl(out / "chunks.jsonl"))
    for d in rows:
        m = d["metadata"]
        require(sha(d["page_content"].encode()) == m["text_sha256"], d["id"])
        if not m.get("needs_source_context"):
            groups[m["text_sha256"]].append(d["id"])
    tally = Counter()
    with (
        (out / "indexable.jsonl").open("w", encoding="utf8", newline="\n") as target,
        (out / "selection.csv").open("w", encoding="utf-8-sig", newline="") as f,
    ):
        writer = csv.writer(f)
        writer.writerow(["id", "decision", "canonical_id", "text_sha256"])
        for d in rows:
            m = d["metadata"]
            digest = m["text_sha256"]
            if m.get("needs_source_context"):
                status = "review"
                canonical = ""
            else:
                candidates = groups[digest]
                canonical = candidates[0]
                status = "duplicate"
                if canonical == d["id"]:
                    status = "eligible"
                    m["equivalent_chunk_ids"] = candidates[1:]
                    target.write(encode(d) + "\n")
            tally[status] += 1
            writer.writerow([d["id"], status, canonical, digest])
    return {k: tally[k] for k in ("eligible", "duplicate", "review")}
