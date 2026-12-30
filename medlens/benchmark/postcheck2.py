"""Independent post-freeze observations kept separate from the matched experiment."""

from medlens.loading.base import read_json, require

from .files import rows, write
from .pilot2 import ROOT, get
from .release import as_tsv, indexed, validate_grade


def reviewed(docs, labels, check=False):
    pool = indexed(labels)
    filters = {r["query_id"]: r["plan"]["filters"] for r in get("plans.jsonl")}
    updates = []
    for q, c, grade, quote, reason in read_json(ROOT / "postcheck.json"):
        require((q, c) not in pool and c in docs and q in filters, "Invalid manual addition")
        if grade:
            require(all(docs[c].metadata.get(f) == v for f, v in filters[q].items()), "Wrong source")
        item = {
            "query_id": q,
            "chunk_id": c,
            "score": grade,
            "quote": quote,
            "reason": reason,
            "judge": "Codex 补查",
            "note": "冻结对照后复核，不计入自动补池统计。",
            "votes": {},
            "evidence_from": "postcheck",
        }
        validate_grade(item, docs[c])
        updates.append(item)
    all_labels = sorted(labels + updates, key=lambda r: (r["query_id"], r["chunk_id"]))
    indexed(all_labels)
    tsv = as_tsv(all_labels)
    path = ROOT / "beir/qrels/dev-reviewed.tsv"
    if check:
        require(
            path.read_text(encoding="utf8") == tsv and get("reviewed.jsonl") == all_labels,
            "Postcheck drift",
        )
    else:
        rows(ROOT / "reviewed.jsonl", all_labels)
        write(path, tsv)
    return {
        "postcheck_pairs": len(updates),
        "postcheck_direct": sum(r["score"] == 2 for r in updates),
        "total": len(all_labels),
        "direct": sum(r["score"] == 2 for r in all_labels),
        "english_direct": sum(
            r["score"] == 2 and docs[r["chunk_id"]].metadata["language"] == "en" for r in all_labels
        ),
    }
