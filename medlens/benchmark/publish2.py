"""Freeze v2 judgments, then measure coverage against the unmodified v1 audit list."""

import csv
import io
from collections import Counter
from pathlib import Path

from medlens.loading.base import checksum, read_json, require

from . import compare_view, review
from .files import corpus, records, rows, save, write
from .grade2 import samples
from .pilot2 import LEXICON, ROOT, RULES, V1, get
from .postcheck2 import reviewed
from .release import adjudicate, as_tsv, grade_counts, indexed
from .smoke import smoke

SHEETS = ("blind_a.json", "blind_b.json", "blind_c.json")
INPUTS = (
    "postcheck.json",
    "queries.jsonl",
    "screening.jsonl",
    "plans.jsonl",
    "similarity.jsonl",
    "control.jsonl",
    "pool.jsonl",
    "pool_lock.json",
    "primary.jsonl",
    "secondary.jsonl",
    *SHEETS,
    "decisions.json",
)
OUTPUTS = (
    "reviewed.jsonl",
    "beir/qrels/dev-reviewed.tsv",
    "reviewed.html",
    "annotations.jsonl",
    "beir/queries.jsonl",
    "beir/qrels/dev.tsv",
    "comparison.json",
    "coverage.csv",
    "probes.csv",
    "rule_checks.csv",
    "smoke.json",
    "review.html",
    "index.html",
)


def verify_sources():
    manifest = read_json(V1 / "manifest.json")
    require(all(checksum(V1 / f) == d for f, d in manifest["sha256"].items()), "v1 file drift")
    lock = read_json(ROOT / "pool_lock.json")
    for p in (
        RULES,
        LEXICON,
        Path(__file__).with_name("expansion.py"),
        ROOT / "control.jsonl",
        ROOT / "plans.jsonl",
        ROOT / "queries.jsonl",
        ROOT / "pool.jsonl",
    ):
        require(checksum(p) == lock["inputs"][p.name], f"Pool inputs changed {p.name}")
    require(lock["corpus"] == manifest["corpus"]["sha256"], "Corpus mismatch")


def assemble_votes():
    verify_sources()
    pool = indexed(get("pool.jsonl"))
    control = indexed(get("control.jsonl"))
    require(all(pool.get(k) == r for k, r in control.items()), "Augmentation overwrote control")
    primary = indexed(get("primary.jsonl"))
    glm = indexed(get("secondary.jsonl"))
    require(primary.keys() == pool.keys(), "Incomplete judgments")
    qs = {r["id"]: r for r in get("queries.jsonl")}
    screening = {r["query_id"]: r for r in get("screening.jsonl")}
    require(
        len(qs) == 20
        and screening.keys() == qs.keys()
        and all(r["valid"] and r["supported"] for r in screening.values()),
        "Unresolved question issue",
    )
    admin = set()
    third = {}
    for sheet in SHEETS:
        for qid, positives in read_json(ROOT / sheet).items():
            require(qid not in admin, "Overlapping reviews")
            admin.add(qid)
            for hit in positives:
                key = (qid, hit["chunk_id"])
                require(key in pool and key not in third and hit["score"] in (1, 2), f"Bad review {key}")
                third[key] = {**hit, "judge": "Codex"}
    require(admin == qs.keys(), "Missing reviews")
    expected = {
        (q, k)
        for q, card in qs.items()
        for k in samples(card, [r for (a, _), r in primary.items() if a == q])
    }
    require(expected == glm.keys(), "Unexpected GLM sample")
    lookup = {}
    flags = set()
    for k, r in primary.items():
        v = {
            "qwen": r,
            "review": third.get(
                k, {"score": 0, "quote": "", "judge": "Codex", "reason": "逐段复核未见所问关系。"}
            ),
        }
        if k in glm:
            v["glm"] = glm[k]
        if len({s["score"] for s in v.values()}) > 1 or any(s.get("quote_review") for s in v.values()):
            flags.add(k)
        lookup[k] = v
    return lookup, flags


def inspect():
    votes, flags = assemble_votes()
    for k in sorted(flags):
        print(*k, " ".join(f"{j}:{r['score']} {r['reason']}" for j, r in votes[k].items()))
    print(len(flags), "flags")


def audit_table(name):
    with (V1.with_name("pilot_v1_audit") / name).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def csvtext(values):
    handle = io.StringIO(newline="")
    writer = csv.DictWriter(handle, fieldnames=list(values[0]))
    writer.writeheader()
    writer.writerows(values)
    return "\ufeff" + handle.getvalue()


def summarize(group, docs):
    return {
        "pairs": len(group),
        "en": sum(docs[c].metadata["language"] == "en" for q, c in group),
        "grades": grade_counts(group.values()),
        "en_grades": grade_counts(
            r for (q, c), r in group.items() if docs[c].metadata["language"] == "en"
        ),
        "direct_topics": sum(
            any(r["score"] == 2 for (a, _), r in group.items() if a == q) for q in {k[0] for k in group}
        ),
        "multiple_direct_topics": sum(
            sum(r["score"] == 2 for (a, _), r in group.items() if a == q) > 1
            for q in {k[0] for k in group}
        ),
    }


def compare(docs, labels):
    # The historical probe IDs are opened ONLY after judgments have been finalized.
    old = indexed(records("annotations.jsonl"))
    new = indexed(labels)
    base = {k: new[k] for k in indexed(get("control.jsonl"))}
    original = indexed(records("pool.jsonl"))
    pool = indexed(get("pool.jsonl"))
    plans = {r["query_id"]: r["plan"] for r in get("plans.jsonl")}
    cards = get("queries.jsonl")
    unchanged = {q["id"] for q in cards if q["old_question"] == q["question"]}
    require(
        {k: v for k, v in original.items() if k[0] in unchanged}
        == {k: pool[k] for k in base if k[0] in unchanged},
        "Control replay drift",
    )
    for q in cards:
        qid = q["id"]
        require(q["question"] == plans[qid]["original_query"], "Question drift")
        require((qid, q["seed_chunk_id"]) in base, "Seed missing")
    for (q, c), r in new.items():
        require(c in docs, "Unknown document")
        if r["score"] or (q, c) not in base:
            require(
                all(docs[c].metadata.get(f) == v for f, v in plans[q]["filters"].items()),
                "Out of scope positive or supplement",
            )

    probes = []
    for r in audit_table("outside_pool.csv"):
        if r["proposal"] != "2":
            continue
        q, c = r["query_id"], r["chunk_id"]
        k = q, c
        require(k not in old and docs[c].metadata["language"] == "en", "Probe not an English omission")
        info = new.get(k, {})
        evidence = pool.get(k, {}).get("provenance", {})
        probes.append(
            {
                "qid": q,
                "chunk_id": c,
                "base": k in base,
                "new": k in new,
                "score": info.get("score"),
                "reason": info.get("reason", "未进入本轮候选池"),
                "channels": "|".join(evidence.get("discovery", {})),
                "qwen": info.get("votes", {}).get("qwen"),
                "review": info.get("votes", {}).get("review"),
                "glm": info.get("votes", {}).get("glm"),
            }
        )
    require(
        len({(r["qid"], r["chunk_id"]) for r in probes}) == len(probes) == 15, "Wrong regression set"
    )
    rules = []
    for r in audit_table("label_review.csv"):
        if r["action"] != "调分":
            continue
        q, c = r["query_id"], r["chunk_id"]
        item = new.get((q, c), {})
        rules.append(
            {
                "qid": q,
                "chunk_id": c,
                "old": old[q, c]["score"],
                "proposal": int(r["proposal"]),
                "final": item.get("score"),
                "same_question": q in unchanged,
                "qwen": item.get("votes", {}).get("qwen"),
                "review": item.get("votes", {}).get("review"),
                "reason": item.get("reason", "未入池"),
            }
        )
    result = []
    for q in cards:
        qid = q["id"]
        item = {
            "qid": qid,
            "old_question": q["old_question"],
            "question": q["question"],
            "criteria": q["criteria"],
            "probes": [p for p in probes if p["qid"] == qid],
        }
        for prefix, group in (("old", old), ("base", base), ("new", new)):
            stats = summarize({k: v for k, v in group.items() if k[0] == qid}, docs)
            item.update(
                {
                    prefix + "_pool": stats["pairs"],
                    prefix + "_en": stats["en"],
                    prefix + "_direct": stats["grades"]["2"],
                    prefix + "_en_direct": stats["en_grades"]["2"],
                }
            )
        result.append(item)
    added = {k: v for k, v in new.items() if k not in base}
    stats = {
        name: summarize(g, docs)
        for name, g in [("old", old), ("base", base), ("new", new), ("added", added)]
    }
    stats["probes"] = {
        "total": len(probes),
        "control": sum(p["base"] for p in probes),
        "new": sum(p["new"] for p in probes),
        "direct": sum(p["score"] == 2 for p in probes),
    }
    stats["rule_checks"] = {
        "total": len(rules),
        "agree": sum(r["proposal"] == r["final"] for r in rules),
    }
    stats["route_mix"] = Counter("+".join(sorted(pool[k]["provenance"]["discovery"])) for k in added)
    stats["unchanged_topics"] = sorted(unchanged)
    stats["same_question_transitions"] = Counter(
        f"{v['score']}->{base[k]['score']}" for k, v in old.items() if k[0] in unchanged
    )
    stats["new_en_direct_excluding_probes"] = sum(
        v["score"] == 2 and docs[k[1]].metadata["language"] == "en"
        for k, v in added.items()
        if k not in {(p["qid"], p["chunk_id"]) for p in probes}
    )
    return {"summary": stats, "rows": result, "rules": rules}, probes


def publish(check=False):
    votes, flags = assemble_votes()
    docs = corpus()
    decisions = read_json(ROOT / "decisions.json")
    labels = adjudicate(votes, flags, decisions, docs)
    comp, probes = compare(docs, labels)
    comp["summary"]["postcheck"] = reviewed(docs, labels, check)
    public = [{"_id": q["id"], "text": q["question"]} for q in get("queries.jsonl")]
    if check:
        require(
            get("annotations.jsonl") == labels and get("beir/queries.jsonl") == public,
            "Publication mismatch",
        )
        require(
            (ROOT / "beir/qrels/dev.tsv").read_text(encoding="utf8") == as_tsv(labels), "TSV mismatch"
        )
        require(
            read_json(ROOT / "comparison.json") == comp
            and read_json(ROOT / "smoke.json") == smoke(ROOT),
            "Stats drift",
        )
    else:
        rows(ROOT / "annotations.jsonl", labels)
        rows(ROOT / "beir/queries.jsonl", public)
        write(ROOT / "beir/qrels/dev.tsv", as_tsv(labels))
        save(ROOT / "comparison.json", comp)
        write(
            ROOT / "coverage.csv",
            csvtext([{k: v for k, v in r.items() if k != "probes"} for r in comp["rows"]]),
        )
        write(ROOT / "probes.csv", csvtext(probes))
        write(ROOT / "rule_checks.csv", csvtext(comp["rules"]))
        save(ROOT / "smoke.json", smoke(ROOT))
        review.render(ROOT)
        review.render(ROOT, source="reviewed.jsonl", page="reviewed.html")
        compare_view.render(ROOT)
    manifest = {
        "dataset": "MedLens retrieval pilot v2",
        "split": "dev",
        "labels": "AI-reviewed; pooled, not exhaustive",
        "corpus_sha256": read_json(ROOT / "pool_lock.json")["corpus"],
        "parent": checksum(V1 / "manifest.json"),
        "qa": {
            "flags": len(flags),
            "decisions": len(decisions),
            "primary": len(labels),
            "secondary": len(get("secondary.jsonl")),
            "positive_quotes": sum(bool(r["quote"]) for r in labels),
            "changed_vs_qwen": sum(r["score"] != r["votes"]["qwen"] for r in labels),
        },
        "summary": comp["summary"],
        "sha256": {p: checksum(ROOT / p) for p in INPUTS + OUTPUTS},
    }
    if check:
        require(read_json(ROOT / "manifest.json") == manifest, "Manifest drift")
    else:
        save(ROOT / "manifest.json", manifest)
    print("OK", len(public), "questions", len(labels), "pairs", grade_counts(labels))
