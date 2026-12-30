"""Post-hoc compression audit. No annotation is available to the online extractor."""

import argparse
from math import ceil
from pathlib import Path
from statistics import fmean, median

from medlens.chunking.text import Budget
from medlens.loading.base import checksum, encode, read_json, require, sha
from medlens.qa.evidence import SYSTEM
from medlens.qa.extract import message, passage, units, verify_parent, verify_spans, visible_ranges
from medlens.qa.links import source_links

from .extract_online import answer_file, verify_answer
from .extract_run import GROUPS, ROOT, SIX, WORK, batch, context, frozen, inputs
from .files import corpus, write
from .rank_eval import csv_text

TEMPLATE = Path(__file__).with_name("extract_view.html")
COUNTS = (
    "tokens",
    "original",
    "prompt_bge",
    "chars",
    "direct",
    "kept",
    "partial",
    "partial_kept",
    "has_direct",
    "covered",
    "units",
    "selected",
    "trimmed",
    "scored",
    "empty",
    "sources",
    "zero_tokens",
    "touched_direct",
    "touched_kept",
)


def summary(group, arm, split):
    rows = [q["arms"][arm]["stats"] for q in group]
    values = {k: sum(r[k] for r in rows) for k in COUNTS}
    times = sorted(r["ms"] for r in rows)
    return {
        "split": split,
        "arm": arm,
        "n": len(rows),
        **values,
        "savings": 1 - values["tokens"] / values["original"],
        "retention": values["kept"] / values["direct"],
        "coverage": values["covered"] / values["has_direct"],
        "mean_ms": fmean(times),
        "median_ms": median(times),
        "p95_ms": times[ceil(0.95 * len(rows)) - 1],
        "mean_tokens": values["tokens"] / len(rows),
    }


def audit_context(ctx, hits, q, budget, arm, ms):
    require(
        ctx["question"] == q["question"] and ctx["prompt"] == message(q["question"], ctx["sources"]),
        "Payload drift",
    )
    require(
        len(ctx["sources"]) == len(hits) and len(ctx["prompt"]) == ctx["context_chars"],
        "Budget mismatch",
    )
    docs = []
    for n, (s, d) in enumerate(zip(ctx["sources"], hits, strict=True), 1):
        m = d.metadata
        verify_parent(d)
        verify_spans(s)
        require(
            s["ref"] == f"S{n}" and s["id"] == d.id and s["raw"] == m["original_text"], "Wrong document"
        )
        require(all(s[k] == v for k, v in source_links(m).items()), "Source link mismatch")
        require(
            all(
                s[k] == m[k]
                for k in (
                    "path",
                    "kind",
                    "start_char",
                    "parent_id",
                    "original_sha256",
                    "text_sha256",
                    "loaded_spans",
                    "loaded_sha256",
                    "parent_text_sha256",
                )
            ),
            "Wrong parent",
        )
        available = units(m)
        indexes = []
        for p in s["spans"]:
            number = p["no"]
            require(
                1 <= number <= len(available)
                and p == {**available[number - 1], "ref": f"S{n}.{number}"},
                "Bad extraction",
            )
            indexes.append(number)
        require(indexes == sorted(set(indexes)) and indexes, "Overlapping units")
        require(
            s["tokens"]
            == budget.count(passage(m, s["spans"]))
            <= s["tokens_before"]
            == m["token_count"],
            "Token drift",
        )
        if arm == "A" or s["tokens_before"] < 256 or s["policy"] in ("protected", "no_gain"):
            require(
                len(indexes) == len(available) and passage(m, s["spans"]) == d.page_content,
                "Unexpected trimming",
            )
        label = q["docs"][s["rerank_rank"] - 1]
        require(d.id == label["id"] and s["unit_count"] == len(available), "Order mismatch")
        quote = label["quote"]
        ok = None
        if label["grade"]:
            require(quote and s["raw"].count(quote) == 1, "Missing or ambiguous benchmark quote")
            lo = s["raw"].index(quote)
            ok = any(a <= lo and lo + len(quote) <= b for a, b in visible_ranges(s["raw"], s["spans"]))
        docs.append({**s, "grade": label["grade"], "annotated": quote, "preserved": ok})
    direct = [d for d in docs if d["grade"] == 2]
    partial = [d for d in docs if d["grade"] == 1]
    touched = [d for d in direct if d["tokens"] < d["tokens_before"]]
    stats = {
        "tokens": sum(d["tokens"] for d in docs),
        "original": sum(d["tokens_before"] for d in docs),
        "prompt_bge": budget.count(ctx["prompt"]),
        "chars": len(ctx["prompt"]),
        "direct": len(direct),
        "kept": sum(d["preserved"] for d in direct),
        "partial": len(partial),
        "partial_kept": sum(d["preserved"] for d in partial),
        "has_direct": int(bool(direct)),
        "covered": int(any(d["preserved"] for d in direct)),
        "units": sum(d["unit_count"] for d in docs),
        "selected": sum(len(d["spans"]) for d in docs),
        "trimmed": sum(d["tokens"] < d["tokens_before"] for d in docs),
        "scored": ctx["scored_units"],
        "empty": sum(d["grade"] == 0 for d in docs),
        "sources": len(docs),
        "zero_tokens": sum(d["tokens"] for d in docs if d["grade"] == 0),
        "touched_direct": len(touched),
        "touched_kept": sum(d["preserved"] for d in touched),
        "ms": ms,
    }
    return {"sources": docs, "stats": stats}


def audit(*, answers):
    run = frozen()
    times = {(r["id"], r["arm"]): r["ms"] for r in run["timings"]}
    data = inputs()
    docs = corpus()
    budget = Budget()
    topics = []
    timings = []
    reviews = read_json(ROOT / "reviews.json") if (ROOT / "reviews.json").exists() else {}
    for q in data["topics"]:
        key = q["id"]
        row = {"id": key, "question": q["question"], "split": q["split"], "arms": {}}
        for arm in GROUPS:
            ctx = context(run, key, arm)
            group = audit_context(ctx, batch(data, q, docs, arm), q, budget, arm, times[key, arm])
            row["arms"][arm] = group
            if key in SIX and answers:
                response = verify_answer(ctx, read_json(answer_file(key, arm)))
                group.update(answer=response, prompt=ctx["prompt"])
                tags = [tag for c in response["claims"] for tag in c["citations"]]
                timings.append(
                    {
                        "id": key,
                        "arm": arm,
                        "status": response["status"],
                        "claims": len(response["claims"]),
                        "cites": len(tags),
                        "unique": len({x["ref"] for x in tags}),
                        "source_count": len({x["chunk"] for x in tags}),
                        **response["usage"],
                        "attempts": response["attempts"],
                        "elapsed_s": response["elapsed_s"],
                    }
                )
        if key in SIX and answers:
            signature = sha(encode([row["arms"][a]["answer"] for a in GROUPS]).encode())
            note = reviews.get(key, {})
            row["answer_sha256"] = signature
            row["review"] = note.get("text", "") if signature == note.get("sha256") else ""
        a, b, c = [row["arms"][k]["sources"] for k in GROUPS]
        require([s["id"] for s in a] == [s["id"] for s in b], "A/B different chunks")
        saved = {s["id"]: [p["no"] for p in s["spans"]] for s in b}
        for s in c:
            if s["id"] in saved:
                require(saved[s["id"]] == [p["no"] for p in s["spans"]], "B/C shared evidence changed")
        topics.append(row)
    require(len(topics) == 50 and len(times) == 150, "Missing comparison")
    metrics = []
    for split in ("all", "dev", "test"):
        selected = [q for q in topics if split == "all" or q["split"] == split]
        for arm in GROUPS:
            r = summary(selected, arm, split)
            r["vs_A"] = 1 - r["tokens"] / sum(q["arms"]["A"]["stats"]["tokens"] for q in selected)
            metrics.append(r)
    return {"metrics": metrics, "topics": topics, "six": list(SIX), "system": SYSTEM, "usage": timings}


def export(data, *, check):
    per = []
    details = []
    for row in data["topics"]:
        for arm, g in row["arms"].items():
            per.append(
                {
                    "id": row["id"],
                    "split": row["split"],
                    "arm": arm,
                    "question": row["question"],
                    **g["stats"],
                }
            )
            for s in g["sources"]:
                details.append(
                    {
                        "id": row["id"],
                        "arm": arm,
                        "ref": s["ref"],
                        "chunk": s["id"],
                        "rerank": s["rerank_rank"],
                        "mmr": s["mmr_rank"],
                        "policy": s["policy"],
                        "before": s["tokens_before"],
                        "after": s["tokens"],
                        "grade": s["grade"],
                        "preserved": s["preserved"],
                        "ids": " ".join(p["ref"] for p in s["spans"]),
                        "quote": s["annotated"],
                    }
                )
    text = encode(data)
    template = TEMPLATE.read_text(encoding="utf8")
    require(template.count("__EXTRACT_DATA__") == 1, "Template is missing a data slot")
    six = [q for q in data["topics"] if q["id"] in SIX]
    require(len(six) == 6 and len(data["usage"]) == 18, "Incomplete answer set")
    files = {
        "metrics.csv": csv_text(data["metrics"]),
        "per_query.csv": csv_text(per),
        "evidence.csv": csv_text(details),
        "usage.csv": csv_text(data["usage"]),
        "results.json": text + "\n",
        "answers.json": encode({"system": SYSTEM, "topics": six}) + "\n",
        "index.html": template.replace("__EXTRACT_DATA__", text.replace("<", r"\u003c")),
    }
    run = frozen()
    manifest = {
        **run["config"],
        "input": checksum(WORK / "run.json"),
        "alignment": checksum(Path(__file__).with_name("extract_run.py")),
        "changed_by_alignment": [
            q["id"]
            for q in data["topics"]
            if any(s.get("batch_changed") for s in q["arms"]["C"]["sources"])
        ],
        "generator": checksum(Path(__file__).parents[1] / "qa/evidence.py"),
        "responses": {
            answer_file(key, arm).name: checksum(answer_file(key, arm)) for key in SIX for arm in GROUPS
        },
        "reranker_files": run["config"]["model"],
        "model": six[0]["arms"]["A"]["answer"]["model"],
        "evaluator": checksum(Path(__file__)),
        "template": checksum(TEMPLATE),
        "review_file": checksum(ROOT / "reviews.json") if (ROOT / "reviews.json").exists() else None,
        "rule": "exact benchmark span inside one visible region of original_text",
        "reviews": sum(bool(q["review"]) for q in six),
        "sha256": {k: sha(v.encode()) for k, v in files.items()},
    }
    files["manifest.json"] = encode(manifest) + "\n"
    for name, body in files.items():
        if check:
            require((ROOT / name).read_bytes() == body.encode(), "Changed output " + name)
        else:
            write(ROOT / name, body)
    print(
        f"50 questions / {len(per)} packets / {len(details)} chunks / 18 answers / {manifest['reviews']} case notes, check={check}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Rebuild offline in memory and compare")
    mode.add_argument(
        "--offline-only", action="store_true", help="Inspect frozen contexts before calling the model"
    )
    args = parser.parse_args()
    data = audit(answers=not args.offline_only)
    if not args.offline_only:
        export(data, check=args.check)
    for r in data["metrics"][:3]:
        print(
            r["arm"],
            r["tokens"],
            "direct",
            r["kept"],
            "/",
            r["direct"],
            "partial",
            r["partial_kept"],
            "/",
            r["partial"],
            "questions",
            r["covered"],
        )


if __name__ == "__main__":
    main()
