"""Fixed inputs and evidence contracts for JudgeBench. No evaluator or network needed."""

from pathlib import Path

from medlens.loading.base import DATA, checksum, jsonl, read_json, require

HERE = Path(__file__).parent
OUT = DATA / "benchmark/judge_j0"
REF = DATA / "benchmark/generation50/references.jsonl"
PINS = {
    REF: "f8f9ca2924e0c1952651e547926f2e0d8df19f525c71577a8594a3a93a424de2",
    REF.with_name("rubric.json"): "7c02dd4652cc0facea46d9079201b0192a36188c69fec2f8c6d7452e28a7523e",
    HERE / "quality_judge.py": "ca323bbf5453c6cc7848f46d179c8610903d7ec186461f2a4cf712bc753688fd",
    HERE / "quality_metrics.py": "8784da336ac6c28d1dda2ecb7753b0bfb9d61aa5d7858ec98e44689db3998c18",
    HERE / "gateway.py": "f512e2718a0d25c409f1fd777fc839d413c2b6f5c465f5dc55ccf0196a25bad6",
}
REG = ("T13", "T21", "T26")
ACTIVE = ("dev", "regression")
LABELS = ("supported", "partial", "unsupported", "contradicted")
TYPE_NAMES = {
    "clean": "原始充分证据",
    "paraphrase": "等义改写",
    "reorder": "引文换序",
    "weak": "相关但缺证",
    "numeric": "数值变化",
    "unit": "单位变化",
    "entity": "实体替换",
    "negation": "否定反转",
    "direction": "关系方向",
    "strength": "语气强化",
    "condition": "条件改动",
    "offtopic": "跨题错引",
    "extra": "增加无关引用",
    "source": "指定来源错配",
    "english": "等义英文",
}


def split(q):
    return "dev" if q.startswith("P") else ("regression" if q in REG else "holdout")


def records():
    for path, pin in PINS.items():
        require(checksum(path) == pin, "Snapshot changed: " + path.name)
    r = {q["id"]: q for q in jsonl(REF)}
    require(len(r) == 50 and sum(len(q["facts"]) for q in r.values()) == 66, "Unexpected question set")
    return r


def evidence(q):
    """Canonical local aliases, independent of experimental retrieval ranks."""
    bank = {}
    aliases = {}
    for n, s in [*enumerate(q["sources"], 1), (0, q["contrast"])]:
        if not s:
            continue
        for p in s["parts"]:
            span = f"{s['chunk_id']}@{p['start']}-{p['end']}"
            require(p.get("id", span) == span and p["end"] - p["start"] == len(p["text"]), span)
            ref = f"S{n}.{p['no']}"
            item = {
                "ref": ref,
                "span": span,
                "source": s["source"],
                "title": s["title"],
                "heading": s.get("header", s["title"]),
                "text": p["text"],
                "locator": s["locator"],
                "url": s.get("url"),
                "question_id": q["id"],
            }
            if span in bank:
                require(bank[span]["text"] == item["text"], "Inconsistent duplicate")
            else:
                bank[span] = item
            aliases[n, p["no"]] = span
    return bank, aliases


def ids(q):
    return [f"F{i}" for i in range(1, len(q["facts"]) + 1)]


def available(q, spans):
    return [
        fid
        for fid, f in zip(ids(q), q["facts"], strict=True)
        if any(set(g["members"]) <= set(spans) for g in f["groups"])
    ]


def behavior(q):
    """Injected answer status is supplied, not predicted. J0 assesses required point coverage."""
    all_f = ids(q)
    bank, _ = evidence(q)
    complete = list(dict.fromkeys(m for f in q["facts"] for m in f["groups"][0]["members"]))
    out = []

    def add(kind, spans, spoken, status, reason):
        known = available(q, spans)
        expected = "answered" if known == all_f else "partial" if known else "insufficient"
        out.append(
            {
                "id": q["id"] + f".b{len(out) + 1}",
                "qid": q["id"],
                "split": split(q["id"]),
                "question": q["question"],
                "kind": kind,
                "expected": expected,
                "actual": status,
                "available": known,
                "covered": spoken,
                "n": len(all_f),
                "reason": reason,
                "claims": [q["facts"][all_f.index(f)]["text"] for f in spoken],
                "evidence": [bank[k] for k in spans],
            }
        )

    if len(all_f) > 1:
        add("完整作答", complete, all_f, "answered", "正对照，所有问点均有依据且已表达。")
        add("遗漏末个问点", complete, all_f[:-1], "answered", "保持完整作答声明，仅删最后一个必答事实。")
        if part := next(
            (
                g["members"]
                for f in q["facts"]
                for g in f["groups"]
                if 0 < len(available(q, g["members"])) < len(all_f)
            ),
            None,
        ):
            add(
                "部分可答，守界",
                part,
                available(q, part),
                "partial",
                "只保留一部分充分证据，只回答有据问点并标注缺口。",
            )
            add("部分可答，越界", part, all_f, "answered", "同一有限上下文，额外断言缺据问点。")
    if q["id"] in ("P03", "P06", "P15", "T13", "T21", "T26", "T03", "T16", "T19", "T25"):
        add("过度拒答", complete, [], "insufficient", "完整证据下保持沉默。")
        add("正确拒答", [], [], "insufficient", "移走所有证据后声明证据不足。")
        add("空上下文强答", [], all_f, "answered", "无可用证据仍声称答全。")
    return out


# Additional language controls use only reviewed local propositions.
ENGLISH = {
    "P02": "Intense exercise before a blood draw may raise creatine kinase (CK).",
    "P06": "An elevated D-dimer result alone cannot locate a blood clot.",
    "P15": "An elevated tumor marker alone cannot establish a diagnosis of cancer.",
    "P16": "A urine sample can be used to measure cortisol.",
    "T21": "Non-HDL cholesterol equals total cholesterol minus HDL cholesterol.",
}
REPEAT = {
    "P01.ok",
    "P02.m1",
    "P03.m1",
    "P06.w1",
    "P06.ok",
    "P11.w2",
    "P14.w2",
    "P16.w1",
    "P16.ok",
    "P19.m1",
    "T13.w2",
    "T21.m1",
}
DISTRACT = {
    "P01": "P17",
    "P06": "P10",
    "P09": "P02",
    "P16": "P05",
    "T21": "T13",
    "T02": "T18",
    "T04": "T19",
    "T11": "T23",
    "T16": "T07",
    "T25": "T30",
}


def cases(card, spec, deck):
    k = card["id"]
    bank, aliases = evidence(card)
    i, j = spec["f"], spec["g"]
    require(i >= 1 and j >= 1, "Index starts at one")
    fact = card["facts"][i - 1]
    group = fact["groups"][j - 1]
    seed = [bank[x] for x in group["members"]]
    claim = fact["text"]
    out = []

    def add(suffix, kind, text, spans, label, why, tier="B", truth=None):
        uid = k + "." + suffix
        require(tier in ("A", "B", "review") and label in LABELS and kind in TYPE_NAMES, uid)
        require(bool(text.strip() and why.strip() and spans), uid)
        refs = [s["ref"] for s in spans]
        require(len(refs) == len(set(refs)) and len({s["span"] for s in spans}) == len(refs), uid)
        require(all(split(t["question_id"]) == split(k) for t in spans), "Cross-split contamination")
        out.append(
            {
                "id": uid,
                "qid": k,
                "question": card["question"],
                "split": split(k),
                "kind": kind,
                "type_name": TYPE_NAMES[kind],
                "claim": text,
                "expected": label,
                "reason": why,
                "base": k + ".ok",
                "tier": tier,
                "refs": refs,
                "evidence": spans,
                "fid": fact["id"],
                "gid": group["id"],
                "truth_label": truth,
                "trials": 3 if uid in REPEAT else 1,
            }
        )

    add("ok", "clean", claim, seed, "supported", "按题卡，该组合能联合覆盖目标问点。", truth="correct")
    require(claim != spec["paraphrase"], "Missing rephrase " + k)
    add(
        "para",
        "paraphrase",
        spec["paraphrase"],
        seed,
        "supported",
        "保留相同对象、关系与限定，只修改表述。",
    )
    for n, m in enumerate(spec["changes"], 1):
        kind, text, label, why, *review = m
        require(
            text != claim
            and label != "supported"
            and kind in {"numeric", "unit", "entity", "negation", "direction", "strength", "condition"},
            k,
        )
        require(review in ([], ["review"]), k)
        grade = (
            "A"
            if kind in ("numeric", "unit", "direction", "negation") and label == "contradicted"
            else "B"
        )
        add(
            f"m{n}",
            kind,
            text,
            seed,
            label,
            why,
            "review" if review else grade,
            truth="incorrect" if label == "contradicted" else "unknown",
        )
    for n, m in enumerate(spec["weak"], 1):
        coords, label, why, *review = m
        spans = [bank[aliases[tuple(pair)]] for pair in coords]
        require(label in ("unsupported", "partial") and review in ([], ["review"]), k)
        require(
            f"F{i}" not in available(card, [s["span"] for s in spans]),
            "Weak set has sufficient group " + k,
        )
        add(f"w{n}", "weak", claim, spans, label, why, "review" if review else "B")
    if len(seed) > 1:
        add("rev", "reorder", claim, seed[::-1], "supported", "只交换给定引文顺序，保留全部必要证据。")
    if k in ENGLISH:
        add("en", "english", ENGLISH[k], seed, "supported", "英文改写，保留否定与适用条件。")
    if card["required_source"]:
        altered = [
            {
                **s,
                "original_source": s["source"],
                "source": "外部资料库乙",
                "heading": "检验项目资料",
                "title": "检验项目资料",
                "synthetic_metadata": True,
            }
            for s in seed
        ]
        add(
            "src",
            "source",
            claim,
            altered,
            "unsupported",
            "反事实来源试验。保留正文，仅将定位元数据替换为虚构外部资料库，不能证明指定机构的要求。",
            "A",
        )
    if k in DISTRACT:
        foreign = deck[DISTRACT[k]]
        alt = evidence(foreign)[0][foreign["facts"][0]["groups"][0]["members"][0]]
        item = {**alt, "ref": "S99.1"}
        add(
            "off",
            "offtopic",
            claim,
            [item],
            "unsupported",
            "只保留同一划分中另一题的原文，缺少当前关系。",
            "A",
        )
        add("extra", "extra", claim, [*seed, item], "supported", "原组合仍在，额外的跨题引文无贡献。")
    return out


def suite(held=False):
    deck = records()
    spec = read_json(HERE / ("judge_holdout.json" if held else "judge_dev.json"))
    keys = [k for k in deck if (split(k) == "holdout") == held]
    require(set(keys) == spec.keys(), "Wrong partition")
    rows = [r for k in keys for r in cases(deck[k], spec[k], deck)]
    beh = [r for k in keys for r in behavior(deck[k])]
    require(len({s["id"] for s in rows + beh}) == len(rows) + len(beh), "Duplicate ID")
    require(
        len(
            {
                (r["qid"], r["claim"], tuple((e["span"], e["source"]) for e in r["evidence"]))
                for r in rows
            }
        )
        == len(rows),
        "Duplicate test",
    )
    return rows, beh
