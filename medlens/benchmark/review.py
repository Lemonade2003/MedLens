"""Build a self-contained, offline review page without retrieval provenance."""

from pathlib import Path

from medlens.chunking.corpus import CHUNKS
from medlens.loading.base import encode, jsonl, require, sha

QUERY_FIELDS = ("id", "question", "entity", "intent", "style", "mode")
LABEL_FIELDS = ("query_id", "chunk_id", "score", "reason", "quote", "judge")
SOURCE_FIELDS = ("title", "organization", "source_id", "locator", "source_url")


def render(folder: Path, *, source="annotations.jsonl", page="review.html") -> None:
    """Embed only the annotated chunks. Bind local review drafts to this exact dataset."""
    queries = [{k: q[k] for k in QUERY_FIELDS} for q in jsonl(folder / "queries.jsonl")]
    ids = {q["id"] for q in queries}
    require(queries and len(ids) == len(queries), "Expected unique questions")

    labels, pairs, wanted = [], set(), set()
    for row in jsonl(folder / source):
        qid, cid = row["query_id"], row["chunk_id"]
        require(qid in ids and (qid, cid) not in pairs, f"Unknown query or duplicate pair: {qid}/{cid}")
        require(type(row["score"]) is int and row["score"] in (0, 1, 2), f"Invalid score: {qid}/{cid}")
        entry = {k: row[k] for k in LABEL_FIELDS}
        entry["votes"] = row.get("votes", {})
        entry["note"] = row.get("note", "")
        labels.append(entry)
        pairs.add((qid, cid))
        wanted.add(cid)
    # Input order can reveal the retrieval order. Keep the displayed order stable across rebuilds.
    labels.sort(key=lambda a: sha(encode([a["query_id"], a["chunk_id"]]).encode()))

    docs = {}
    for doc in jsonl(CHUNKS):
        if doc["id"] in wanted:
            meta = {k: doc["metadata"].get(k) for k in SOURCE_FIELDS}
            docs[doc["id"]] = dict(meta, text=doc["page_content"])
    require(docs.keys() == wanted, f"Missing chunks: {wanted - docs.keys()}")

    payload = encode({"queries": queries, "labels": labels, "docs": docs})
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    # A literal </script> terminates even a non-executable JSON block.
    if folder.name == "pilot_v2":
        suffix = "PILOT V2 + 冻结后补查" if page == "reviewed.html" else "PILOT V2 · 冻结对照"
        template = template.replace("PILOT V1", suffix)
    html = template.replace("@BATCH@", sha(payload.encode()))
    html = html.replace("@DATA@", payload.replace("<", r"\u003c"))
    (folder / page).write_text(html, encoding="utf-8", newline="\n")
