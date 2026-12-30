"""MedLens generation reference set. Offline preparation only, no model or scoring."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from medlens.loading.base import DATA, checksum, encode, jsonl, read_json, require, sha
from medlens.qa.extract import message, units, verify_parent, verify_spans
from medlens.qa.links import source_links

from .files import CORPUS_SHA, corpus, write
from .rank_eval import csv_text

HERE = Path(__file__).parent
BASE = DATA / "benchmark"
OUT = BASE / "generation50"
TEMPLATE = HERE / "generation50_view.html"
NOTES = [HERE / ("gen_" + x + ".json") for x in ["p", "t1", "t2"]]
RULES = HERE / "generation50_rules.json"
EXAMPLES = HERE / "generation50_examples.json"
QUESTIONS = BASE / "pilot_v2/queries.jsonl"
CARDS = HERE / "release50_cards.json"
EXTRACT = BASE / "extract50/results.json"
MMR = BASE / "mmr50/results.json"
PINS = {
    QUESTIONS: "dfe2d844855f450ba9e6fac98192494e9dd50adefa562cf5b5e430cfda119d4b",
    CARDS: "9d300bac73c26ea97395956aa2e0e782081b37d0eff26a8360c99f83402ac2fe",
    EXTRACT: "4ae8618b699b4ce0eb6646905a90195322d8a19b24fe1e9502b57b7c77c72e00",
    MMR: "03784001e9809506d9f3f8b02d22325487990c451053f2365ae9591e90f1566d",
}
IDS = [f"{c}{i:02d}" for c, n in (("P", 20), ("T", 30)) for i in range(1, n + 1)]
TYPES = {"术语定义", "来源与用途", "机制解释", "异常与局限", "标本与流程", "数值与区间", "计算与组成"}
ORG = {
    "P03": "绍兴市人民医院",
    "P04": "NIDDK",
    "P09": "青岛市第八人民医院",
    "P11": "Centers for Disease Control and Prevention",
    "P19": "苏州科技城医院（南京大学医学院附属苏州医院）",
    "T13": "保定市第一中心医院",
    "T16": "青岛市第八人民医院",
    "T18": "绍兴市人民医院",
}
ARMS = "ABC"


def parse_support(spec):
    """Rank 0 is the original seed if absent from rerank. '+' joins required units across chunks."""
    require(
        isinstance(spec, str)
        and re.fullmatch(
            r"(?:0|[1-9][0-9]*):[1-9]\d*(?:,[1-9]\d*)*(?:\+(?:0|[1-9]\d*):[1-9]\d*(?:,[1-9]\d*)*)*", spec
        ),
        f"Invalid evidence group {spec}",
    )
    pairs = []
    for part in spec.split("+"):
        rank, nums = part.split(":")
        pairs.extend((int(rank), int(n)) for n in nums.split(","))
    require(len(pairs) == len(set(pairs)), "Repeated evidence in a group")
    return tuple(sorted(pairs))


def status(flags):
    require(flags, "Empty fact list")
    return "answered" if all(flags) else "partial" if any(flags) else "insufficient"


def validate_card(card, key):
    require(
        set(card) == {"id", "type", "constraints", "facts", "boundary"}
        and card["id"] == key
        and card["type"] in TYPES,
        f"{key}: wrong card schema",
    )
    fields = card["constraints"]
    require(isinstance(fields, dict) and fields and card["facts"], key + " missing constraints/facts")
    texts = [card["boundary"], *fields.keys(), *fields.values()]
    for f in card["facts"]:
        require(
            set(f) == {"text", "accept", "supports"}
            and isinstance(f["supports"], list)
            and f["supports"],
            key + " incomplete fact",
        )
        texts.extend([f["text"], f["accept"]])
        keys = [parse_support(s) for s in f["supports"]]
        require(len(set(keys)) == len(keys), key + " repeated support group")
    require(len({f["text"] for f in card["facts"]}) == len(card["facts"]), key + " duplicated fact")
    require(all(isinstance(s, str) and s.strip() for s in texts), key + " missing annotation")


def context_map(key, topic, ranked, docs):
    # Ignore saved model outputs, generation reviews and chunk-level grades for all labels.
    slots = {}
    messages = {}
    for a in ARMS:
        packet = topic["arms"][a]
        sources = packet["sources"]
        require(len(sources) == (2 if key == "P19" else 5), key + " incomplete context")
        prompt = message(topic["question"], sources)
        require(prompt == packet.get("prompt", prompt), key + " changed prompt")
        messages[a] = sha(prompt.encode())
        slots[a] = {}
        for i, s in enumerate(sources, 1):
            rank = s["rerank_rank"]
            require(
                1 <= rank <= len(ranked)
                and s["ref"] == f"S{i}"
                and s["id"] == ranked[rank - 1]["id"]
                and rank not in slots[a],
                key + " bad mapping",
            )
            m = docs[s["id"]].metadata
            require(
                s["raw"] == m["original_text"]
                and s["header"] == m["context_header"]
                and s["parent_id"] == m["parent_id"],
                key + " source drift",
            )
            verify_spans(s)
            full = units(m)
            selected = {}
            for p in s["spans"]:
                no = p["no"]
                require(
                    1 <= no <= len(full)
                    and p == {**full[no - 1], "ref": f"S{i}.{no}"}
                    and no not in selected,
                    key + " bad context span",
                )
                selected[no] = p["ref"]
            require(selected and (a != "A" or len(selected) == len(full)), key + " incomplete baseline")
            slots[a][rank] = {"id": s["id"], "ref": s["ref"], "units": selected}
    require(list(slots["A"]) == list(slots["B"]), key + " A/B retrieval drift")
    return slots, messages


def evidence_doc(key, doc, rank, slots):
    verify_parent(doc)
    m = doc.metadata
    links = source_links(m)
    require(links["local_href"], key + " missing original " + doc.id)
    if key in ORG:
        require(links["source"] == ORG[key], key + " evidence from wrong institution")
    return {
        "chunk_id": doc.id,
        "rank": rank or None,
        **links,
        "collection_id": m["collection"],
        "header": m["context_header"],
        "parent_id": m["parent_id"],
        "chunk_sha256": m["text_sha256"],
        "original_sha256": m["original_sha256"],
        "loaded_sha256": m["loaded_sha256"],
        "slots": {a: slots[a].get(rank, {}).get("ref") for a in ARMS},
        "parts": {},
    }, units(m)


def group_state(group, evidence, arm):
    """Each member is necessary within this annotated example; alternatives are OR."""
    present = []
    missing = []
    for eid in group:
        quote = evidence[eid]
        if quote["refs"][arm]:
            present.append(quote["refs"][arm])
        else:
            reason = "omitted" if quote["in_chunk"][arm] else "not_selected"
            missing.append({"id": eid, "cause": reason})
    return {"complete": not missing, "refs": present, "missing": missing}


def compile_item(card, seed, topic, ranking, docs, example=None):
    key = topic["id"]
    validate_card(card, key)
    dev = key.startswith("P")
    seed_id = seed["seed_chunk_id" if dev else "seed"]
    text = seed["question" if dev else "text"]
    require(
        key == seed["id"] == ranking["id"]
        and text == topic["question"] == ranking["question"]
        and topic["split"] == ("dev" if dev else "test"),
        key + " mismatched question",
    )
    ranked = ranking["docs"]
    sources = {i: row["id"] for i, row in enumerate(ranked, 1)}
    require(len(sources) == len(set(sources.values())), key + " repeated chunk")
    srank = next((n for n, v in sources.items() if v == seed_id), 0)
    if not srank:
        sources[0] = seed_id
    require(seed_id in docs, key + " missing seed")
    if not dev:
        require(
            seed["quote"] in docs[seed_id].metadata["original_text"],
            key + " release quote not in source",
        )
    slots, messages = context_map(key, topic, ranked, docs)
    index = {}
    segments = {}
    evidence = {}

    def resolve(rank, no):
        require(rank in sources, f"{key} unknown rank {rank}")
        if rank not in index:
            doc = docs[sources[rank]]
            if rank:
                require(doc.page_content == ranked[rank - 1]["text"], key + " mismatched rerank source")
            index[rank], segments[rank] = evidence_doc(key, doc, rank, slots)
        require(1 <= no <= len(segments[rank]), f"{key} invalid unit {rank}:{no}")
        s = segments[rank][no - 1]
        chunk = index[rank]["chunk_id"]
        eid = f"{chunk}@{s['start']}-{s['end']}"
        if eid not in evidence:
            record = {
                "id": eid,
                "chunk_id": chunk,
                **s,
                "refs": {a: slots[a].get(rank, {}).get("units", {}).get(no) for a in ARMS},
                "in_chunk": {a: rank in slots[a] for a in ARMS},
            }
            evidence[eid] = record
            index[rank]["parts"][no] = record
        return eid

    facts = []
    for i, f in enumerate(card["facts"], 1):
        fid = f"{key}.F{i}"
        groups = []
        for j, spec in enumerate(f["supports"], 1):
            members = [resolve(*pair) for pair in parse_support(spec)]
            groups.append(
                {
                    "id": f"{fid}.G{j}",
                    "members": members,
                    "states": {a: group_state(members, evidence, a) for a in ARMS},
                }
            )
        facts.append({"id": fid, "text": f["text"], "accept": f["accept"], "groups": groups})
    arms = {}
    for arm in ARMS:
        support = {
            f["id"]: [g["id"] for g in f["groups"] if g["states"][arm]["complete"]] for f in facts
        }
        visible = [fid for fid, ids in support.items() if ids]
        missing = [fid for fid, ids in support.items() if not ids]
        arms[arm] = {
            "expected": status(list(support.values())),
            "support": support,
            "available": visible,
            "missing": missing,
            "message_sha256": messages[arm],
            "complete_groups": sum(len(l) for l in support.values()),
        }
    contrast = None
    if example:
        rank, numbers, why = example
        require(why and numbers and len(numbers) == len(set(numbers)), key + " invalid contrast")
        s = topic["arms"]["A"]["sources"][rank - 1]
        require(
            s["rerank_rank"] == rank and all(1 <= n <= len(s["spans"]) for n in numbers),
            key + " invalid contrast spans",
        )
        doc = docs[s["id"]]
        verify_parent(doc)
        contrast = {
            "rank": rank,
            "reason": why,
            "chunk_id": s["id"],
            **source_links(doc.metadata),
            "parts": [
                {
                    **{k: v for k, v in s["spans"][n - 1].items() if k != "ref"},
                    "refs": {a: slots[a].get(rank, {}).get("units", {}).get(n) for a in ARMS},
                }
                for n in numbers
            ],
        }
    seed_doc = docs[seed_id]
    verify_parent(seed_doc)
    seed_links = source_links(seed_doc.metadata)
    require(seed_links["local_href"], key + " missing seed file")
    for d in index.values():
        d["parts"] = sorted(d["parts"].values(), key=lambda r: r["no"])
    return {
        "id": key,
        "split": topic["split"],
        "question": text,
        "type": card["type"],
        "intent": seed["intent"],
        "criteria": seed["criteria"],
        "required_source": ORG.get(key),
        "constraints": card["constraints"],
        "boundary": card["boundary"],
        "seed": {"chunk_id": seed_id, "rank": srank or None, **seed_links},
        "corpus_answerable": all(f["groups"] for f in facts),
        "contrast": contrast,
        "facts": facts,
        "sources": list(index.values()),
        "arms": arms,
    }


def stats(items):
    facts = [f for q in items for f in q["facts"]]
    groups = [g for f in facts for g in f["groups"]]
    by_arm = {}
    for a in ARMS:
        by_arm[a] = {
            state: sum(q["arms"][a]["expected"] == state for q in items)
            for state in ("answered", "partial", "insufficient")
        }
        by_arm[a].update(
            available=sum(len(q["arms"][a]["available"]) for q in items),
            groups=sum(g["states"][a]["complete"] for g in groups),
            lost_from_A=sum(
                g["states"]["A"]["complete"] and not g["states"][a]["complete"] for g in groups
            ),
            gained_vs_A=sum(
                not g["states"]["A"]["complete"] and g["states"][a]["complete"] for g in groups
            ),
        )
    return {
        "questions": len(items),
        "facts": len(facts),
        "groups": len(groups),
        "arms": by_arm,
        "multi_fact": sum(len(t["facts"]) > 1 for t in items),
        "multi_unit": sum(len(g["members"]) > 1 for g in groups),
        "multi_chunk": sum(len({e.rsplit("@", 1)[0] for e in g["members"]}) > 1 for g in groups),
        "type_counts": dict(Counter(q["type"] for q in items)),
        "source_restricted": [q["id"] for q in items if q["required_source"]],
        "ai_only": [
            q["id"] for q in items if all(s["collection_id"] == "ai_curated" for s in q["sources"])
        ],
        "practice": sum(bool(q["contrast"]) for q in items),
        "no_seed": [
            q["id"] for q in items if q["seed"]["chunk_id"] not in {s["chunk_id"] for s in q["sources"]}
        ],
        "missing_in_B": [q["id"] for q in items if q["arms"]["B"]["missing"]],
        "lost_in_B": [
            q["id"]
            for q in items
            if q["arms"]["A"]["complete_groups"] > q["arms"]["B"]["complete_groups"]
        ],
        "sources": len({s["chunk_id"] for q in items for s in q["sources"]}),
        "spans": len({p["id"] for q in items for s in q["sources"] for p in s["parts"]}),
    }


def build():
    for path, digest in PINS.items():
        require(
            checksum(path) == digest,
            "Source changed. Review against frozen version before updating " + str(path),
        )
    rules = read_json(RULES)
    notes = [q for p in NOTES for q in read_json(p)]
    seeds = [*jsonl(QUESTIONS), *read_json(CARDS)]
    contexts = read_json(EXTRACT)["topics"]
    rankings = read_json(MMR)["topics"]
    for rows in (notes, seeds, contexts, rankings):
        require([r["id"] for r in rows] == IDS, "Missing, repeated, or reordered ids")
    examples = read_json(EXAMPLES)
    require(set(examples) <= set(IDS), "Unknown contrast")
    docs = corpus()
    topics = [
        compile_item(n, s, c, r, docs, examples.get(n["id"]))
        for n, s, c, r in zip(notes, seeds, contexts, rankings, strict=True)
    ]
    total = stats(topics)
    return {
        "rubric": rules,
        "topics": topics,
        "stats": {"all": total, "dev": stats(topics[:20]), "test": stats(topics[20:])},
    }


def lines(rows):
    return "".join(encode(r) + "\n" for r in rows)


def public_questions(topics):
    # Never give benchmark internals to a generator, including question category and expected action.
    return ({"id": q["id"], "question": q["question"]} for q in topics)


def export(data, *, check):
    topics = data["topics"]
    facts = []
    coverage = []
    labels = []
    references = []
    for q in topics:
        references.append({k: v for k, v in q.items() if k != "arms"})
        for a, g in q["arms"].items():
            labels.append({"id": q["id"], "arm": a, **g})
            coverage.append(
                {
                    "id": q["id"],
                    "split": q["split"],
                    "type": q["type"],
                    "arm": a,
                    "expected": g["expected"],
                    "facts": len(q["facts"]),
                    "available": len(g["available"]),
                    "missing": " ".join(g["missing"]),
                    "available_groups": g["complete_groups"],
                    "total_groups": sum(len(f["groups"]) for f in q["facts"]),
                }
            )
        for f in q["facts"]:
            facts.append(
                {
                    "id": q["id"],
                    "question": q["question"],
                    "fact_id": f["id"],
                    "fact": f["text"],
                    "accept": f["accept"],
                    "constraints": encode(q["constraints"]),
                    "boundary": q["boundary"],
                    **{a: len(q["arms"][a]["support"][f["id"]]) for a in ARMS},
                }
            )
    template = TEMPLATE.read_text(encoding="utf8")
    require(template.count("__GENERATION_DATA__") == 1, "Bad template")
    files = {
        "questions.jsonl": lines(public_questions(topics)),
        "references.jsonl": lines(references),
        "context_labels.jsonl": lines(labels),
        "coverage.csv": csv_text(coverage),
        "facts.csv": csv_text(facts),
        "rubric.json": json.dumps(data["rubric"], ensure_ascii=False, indent=2) + "\n",
        "summary.json": json.dumps(data["stats"], ensure_ascii=False, indent=2) + "\n",
        "index.html": template.replace("__GENERATION_DATA__", encode(data).replace("<", r"\u003c")),
    }
    manifest = {
        "version": data["rubric"]["version"],
        "scope": "reference facts and context availability only",
        "corpus": CORPUS_SHA,
        "inputs": {
            p.relative_to(DATA.parent).as_posix(): checksum(p)
            for p in [*PINS, *NOTES, RULES, EXAMPLES, TEMPLATE, Path(__file__)]
        },
        "counts": {"questions": len(topics), "facts": len(facts), "labels": len(labels)},
        "sha256": {k: sha(v.encode()) for k, v in files.items()},
    }
    files["manifest.json"] = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    for filename, body in files.items():
        path = OUT / filename
        if check:
            require(path.read_bytes() == body.encode(), "Changed export " + filename)
        else:
            write(path, body)
    print("check", check, encode(data["stats"]["all"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--check", action="store_true", help="Recompute offline in memory and compare byte for byte"
    )
    export(build(), check=cli.parse_args().check)
