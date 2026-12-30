"""Build an offline study page with checks against the original retrieval packets."""

from collections import Counter
from pathlib import Path

from medlens.chunking.corpus import read_inputs
from medlens.llm import MODEL
from medlens.loading.base import encode, read_json, require, sha

from .context import MAX_CHARS, TOP_K
from .demo import ROOT, WORK, checked, packets
from .generation import SYSTEM
from .links import source_links

HERE = Path(__file__).parent


def assemble():
    reviewed = read_json(ROOT / "reviews.json") if (ROOT / "reviews.json").exists() else {}
    first = read_json(WORK / "first.json") if (WORK / "first.json").exists() else {"examples": []}
    prior = {q["id"]: q for q in first["examples"]}
    docs = {d.id: d for d in read_inputs()[0]}
    examples = []
    for item in packets():
        row = checked(item)
        key = row["id"]
        note = reviewed.get(key, {})
        row["review"] = note.get("text", "") if note.get("sha256") == sha(encode(row).encode()) else ""
        previous = prior.get(key)
        if previous and row["prompt"] == previous["prompt"]:
            require(
                previous["request_sha256"]
                == sha(encode([MODEL, first["system"], row["prompt"]]).encode()),
                "Changed initial run",
            )
            row["first"] = {k: previous[k] for k in ("status", "claims", "gap", "usage")}
        seen = set()
        for n, hit in enumerate(row["ranking"], 1):
            doc = docs[hit["id"]]
            require(hit["rank"] == n and doc.id not in seen, f"{key} bad ranking")
            require(all(doc.metadata.get(k) == v for k, v in row["filters"].items()), "Wrong origin")
            seen.add(doc.id)
            if not hit["ref"]:
                # Inspection only. This is never supplied to the generator.
                hit["excluded"] = {**source_links(doc.metadata), "text": doc.page_content}
        examples.append(row)
    return {
        "model": MODEL,
        "system": SYSTEM,
        "first_system": first.get("system", ""),
        "examples": examples,
    }


def publish(*, check=False):
    data = assemble()
    template = (HERE / "view.html").read_text(encoding="utf8")
    require(template.count("__QA_DATA__") == 1, "Missing data slot")
    content = encode(data)
    page = template.replace("__QA_DATA__", content.replace("<", r"\u003c"))
    rows = data["examples"]
    claims = [c for q in rows for c in q["claims"]]
    sources = [s for q in rows for s in q["sources"]]
    stats = {
        "model": MODEL,
        "topics": [q["id"] for q in rows],
        "corpus_sha256": rows[0]["corpus_sha256"],
        "policy": {
            "top_k": TOP_K,
            "max_user_chars": MAX_CHARS,
            "retrieval": "B",
            "rrf_c": 60,
            "per_route_k": 10,
            "fusion_k": 10,
            "rerank_query": "original",
            "compression": False,
            "mmr": False,
        },
        "status": dict(Counter(q["status"] for q in rows)),
        "claims": len(claims),
        "literal_citations": sum(len(c["citations"]) for c in claims),
        "cited_slots": sum(len({t["ref"] for c in q["claims"] for t in c["citations"]}) for q in rows),
        "context_slots": len(sources),
        "local_links": sum(bool(s["local_href"]) for s in sources),
        "reviewed": sum(bool(q["review"]) for q in rows),
        "generation_usage": {
            k: sum(q["usage"].get(k) or 0 for q in rows) for k in ("prompt_tokens", "completion_tokens")
        },
    }
    artifacts = {"answers.json": content + "\n", "index.html": page}
    stats["sha256"] = {k: sha(v.encode()) for k, v in artifacts.items()}
    artifacts["manifest.json"] = encode(stats) + "\n"
    for filename, body in artifacts.items():
        path = ROOT / filename
        if check:
            require(path.read_bytes() == body.encode(), f"{filename} differs from audited source")
        else:
            path.write_text(body, encoding="utf8", newline="\n")
    print(encode(stats))
