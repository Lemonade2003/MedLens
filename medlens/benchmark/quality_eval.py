"""Compile the six frozen cases, audit IDs and publish the diagnostic view. Offline only."""

import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from statistics import fmean

from medlens.llm import MODEL
from medlens.loading.base import checksum, encode, read_json, require, sha

from .files import write
from .quality_judge import ARMS, PINS, QWEN, ROOT, SIX, Judge, evaluate, evidence_map, prepared
from .quality_metrics import aggregate
from .rank_eval import csv_text

HERE = Path(__file__).parent
TEMPLATE = HERE / "quality_view.html"
REVIEW = HERE / "quality_notes.json"


def canonical(s):
    return (
        re.sub(r"\s+", "", unicodedata.normalize("NFKC", s))
        .translate(str.maketrans({x: "-" for x in "—–至~−"}))
        .lower()
    )


def match_interval(text, c):
    a, b, unit = (re.escape(canonical(c[k])) for k in ("下限", "上限", "单位"))
    return bool(re.search(rf"(?<![\d.]){a}-{b}{unit}(?![a-z0-9/])", canonical(text)))


def interval_check(job):
    """Conservative format checks. Deliberately no silent conversions or semantic overrides."""
    card = job["card"]
    c = card["constraints"]
    if not {"下限", "上限", "单位", "年龄档", "性别", "项目"} <= c.keys():
        return None
    claims = job["answer"]["claims"]
    bank = evidence_map(job)
    sex = canonical(c["性别"])[:1]
    people = canonical(c["年龄档"]).replace("岁", "")
    term = re.search(r"[A-Za-z][A-Za-z0-9-]*", c["项目"])
    term = canonical(term.group() if term else c["项目"])
    hits = []
    for n, claim in enumerate(claims, 1):
        text = canonical(claim["text"])
        if not (
            match_interval(text, c)
            and sex in text
            and term in text
            and re.search(r"(?<!\d)" + re.escape(people) + r"(?!\d)", text.replace("岁", ""))
        ):
            continue
        by_source = {}
        for cite in claim["citations"]:
            if card["required_source"] and bank[cite["ref"]][0] != card["required_source"]:
                continue
            by_source.setdefault(cite["chunk"], []).append(cite["quote"])
        for fields in by_source.values():
            if not any(term in canonical(field) for field in fields):
                continue
            for t in fields:
                found = re.search(sex + r"(?:性)?[:：]([^男女]*)", canonical(t))
                if not found:
                    continue
                for portion in re.split(r"[;；]", found[1]):
                    if people in portion.replace("岁", "") and match_interval(portion, c):
                        hits.append(n)
    return {
        "matched": bool(hits),
        "claims": sorted(set(hits)),
        "constraints": c,
        "note": "已在同一来源匹配机构、项目、性别、年龄档、端点和单位。"
        if hits
        else "区间格式或所引分组未匹配，请核对原文，不作自动改分。",
    }


def audit(job, row):
    bank = evidence_map(job)
    for atom in row["atoms"]:
        require(set(atom["context"]["refs"]) <= bank.keys(), "Unseen span")
        claim = row["answer"]["claims"][atom["claim"] - 1]
        require(
            set(atom["citation"]["refs"]) <= {r["ref"] for r in claim["citations"]},
            "Leak between claims",
        )
    for claim in row["answer"]["claims"]:
        for c in claim["citations"]:
            require(c["quote"] == bank[c["ref"]][-1], "Mismatched quotation")
    row["context_order"] = list(bank)
    row["interval"] = interval_check(job)
    if row["interval"] and not row["interval"]["matched"]:
        row["flags"].append(row["interval"]["note"])
    if row["counts"]["unknown"]:
        row["flags"].append(
            f"{row['counts']['unknown']} 个断言无法从参考资料核实，未纳入事实正确率分母。"
        )
    # Prior known sufficient examples vs the refs actually attached to the mapped atoms.
    # This is diagnostic, not a whitelist and never overrides the independent semantic judge.
    for f, spec in zip(row["facts"], job["card"]["facts"], strict=True):
        used = {
            ref["ref"]
            for atom in row["atoms"]
            if atom["id"] in f["atoms"]
            for ref in row["answer"]["claims"][atom["claim"] - 1]["citations"]
        }
        paths = [g for g in spec["groups"] if g["states"][job["arm"]]["complete"]]
        f["matched_groups"] = [g["id"] for g in paths if set(g["states"][job["arm"]]["refs"]) <= used]
        f["corroborated"] = bool(f["grounded"] and f["matched_groups"])
        linked = {atom["claim"] for atom in row["atoms"] if atom["id"] in f["atoms"]}
        known = [set(g["states"][job["arm"]]["refs"]) for g in paths if g["id"] in f["matched_groups"]]
        approved = {link["ref"] for link in row["links"] if link["claim"] in linked and link["useful"]}
        f["disputed_refs"] = sorted(set.intersection(*known) - approved) if known else []
        if f["disputed_refs"]:
            row["flags"].append(
                f"{f['id']} 已命中的组合均需 {'、'.join(f['disputed_refs'])}，裁判却未把它计入有效引用，需复核。"
            )
        if f["grounded"] and not f["matched_groups"]:
            row["flags"].append(f"{f['id']} 被判有据，但未匹配已标充分组合，请检查是否为等价依据。")
        if not f["grounded"] and f["matched_groups"]:
            row["flags"].append(f"{f['id']} 引用了已标充分组合，但未通过语义评测。")
    row["counts"]["corroborated"] = sum(f["corroborated"] for f in row["facts"])
    row["metrics"]["corroborated_coverage"] = row["counts"]["corroborated"] / row["counts"]["facts"]
    return row


def analyze():
    judge = Judge(online=False)
    jobs = prepared(judge, 4)
    outputs = evaluate(judge, jobs, 4)
    topics = {k: {"id": k, "arms": {}} for k in SIX}
    notes = read_json(REVIEW)
    require(set(notes) == set(SIX), "Missing independent review")
    for j, o in zip(jobs, outputs, strict=True):
        topic = topics[j["id"]]
        topic["question"] = j["question"]
        topic["arms"][j["arm"]] = audit(j, o)
        topic["review"] = notes[j["id"]]
    require(
        len(outputs) == 18 and all(set(t["arms"]) == set(ARMS) for t in topics.values()), "Not paired"
    )
    summary = []
    for a in ARMS:
        group = [t["arms"][a] for t in topics.values()]
        r = aggregate(group, a)
        r["macro"] = {
            k: fmean(nonempty)
            if (nonempty := [s["metrics"][k] for s in group if s["metrics"][k] is not None])
            else None
            for k in r["metrics"]
        }
        summary.append(r)
    paths = [judge.paths[k] for k in sorted(judge.paths)]
    logs = [
        {
            "stage": p.parent.name,
            "sha256": p.stem,
            "result_digest": checksum(p),
            "seconds": read_json(p)["seconds"],
            "retries": len(read_json(p)["retries"]),
        }
        for p in paths
    ]
    require(all(log["result_digest"] for log in logs), "Empty cache")
    return {
        "generator": MODEL,
        "judge": QWEN,
        "summary": summary,
        "topics": list(topics.values()),
        "calls": logs,
        "stage_counts": dict(Counter(t["stage"] for t in logs)),
    }


def export(data, check):
    samples = []
    atoms = []
    facts = []
    links = []
    subs = []
    warnings = []
    for q in data["topics"]:
        for a, row in q["arms"].items():
            key = {"id": q["id"], "arm": a}
            warnings.extend({**key, "flag": text} for text in row["flags"])
            samples.append(
                {
                    **key,
                    "expected": row["expected"],
                    "actual": row["answer"]["status"],
                    **row["counts"],
                    **row["metrics"],
                    "warnings": " / ".join(row["flags"]),
                }
            )
            for f in row["facts"]:
                facts.append(
                    {
                        **key,
                        **{
                            k: (" ".join(v) if isinstance(v, list) else v)
                            for k, v in f.items()
                            if k != "id"
                        },
                        "fact_id": f["id"],
                    }
                )
            for t in row["atoms"]:
                record = {**key, "claim": t["claim"], "atom": t["id"], "text": t["text"]}
                for role in ["correctness", "context", "citation"]:
                    record.update({role: t[role]["label"], role + "_reason": t[role]["reason"]})
                    if role != "correctness":
                        record[role + "_refs"] = " ".join(t[role]["refs"])
                atoms.append(record)
            for link in row["links"]:
                c = next(
                    x
                    for x in row["answer"]["claims"][link["claim"] - 1]["citations"]
                    if x["ref"] == link["ref"]
                )
                links.append({**key, **link, **c})
            for sub in row["subsets"]:
                subs.append({**key, **sub})
    body = encode(data)
    template = TEMPLATE.read_text(encoding="utf8")
    require(template.count("__QUALITY_DATA__") == 1, "Missing HTML data slot")
    files = {
        "results.json": body + "\n",
        "metrics.csv": csv_text(
            [{"arm": s["arm"], "n": s["n"], **s["counts"], **s["metrics"]} for s in data["summary"]]
        ),
        "per_answer.csv": csv_text(samples),
        "atoms.csv": csv_text(atoms),
        "facts.csv": csv_text(facts),
        "citations.csv": csv_text(links),
        "subsets.jsonl": "".join(encode(s) + "\n" for s in subs),
        "calls.csv": csv_text(data["calls"]),
        "review_queue.csv": csv_text(warnings) if warnings else "id,arm,flag\n",
        "index.html": template.replace("__QUALITY_DATA__", body.replace("<", r"\u003c")),
    }
    manifest = {
        "inputs": {str(p.relative_to(ROOT.parents[2]).as_posix()): h for p, h in PINS.items()},
        "modules": {
            p.name: checksum(p)
            for p in [
                TEMPLATE,
                REVIEW,
                Path(__file__),
                HERE / "quality_judge.py",
                HERE / "quality_metrics.py",
                HERE / "gateway.py",
            ]
        },
        "counts": {
            "samples": len(samples),
            "atoms": len(atoms),
            "facts": len(facts),
            "links": len(links),
            "subsets": len(subs),
        },
        "generator": MODEL,
        "judge": QWEN,
        "temperature": 0,
        "thinking": False,
        "calibrated": False,
        "stage_counts": data["stage_counts"],
        "files": {k: sha(v.encode()) for k, v in files.items()},
    }
    files["manifest.json"] = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    for k, v in files.items():
        path = ROOT / k
        if check:
            require(path.read_bytes() == v.encode(), "Stale report " + k)
        else:
            write(path, v)
    print("Quality evaluation", check, manifest["counts"], manifest["stage_counts"])
    for item in data["summary"]:
        print(item["arm"], encode(item["counts"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true", help="Recompute locally, never write")
    export(analyze(), cli.parse_args().check)
