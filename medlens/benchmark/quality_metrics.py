"""Deterministic answer-level counts and pooled micro rates, independent of the judge."""

from collections import Counter
from copy import deepcopy

from medlens.loading.base import require

STATES = ("answered", "partial", "insufficient")
CORRECTNESS = ("correct", "incorrect", "unknown")
SUPPORT = ("supported", "partial", "unsupported", "contradicted")


def _rates(c, n):
    """Keep rates with an empty denominator undefined, including on abstentions."""

    def ratio(hits, total):
        return hits / total if total else None

    verified = c["correct"] + c["incorrect"]
    return {
        **(
            {"corroborated_coverage": ratio(c["corroborated"], c["facts"])}
            if "corroborated" in c
            else {}
        ),
        "correctness": ratio(c["correct"], verified),
        "verification": ratio(verified, c["atoms"]),
        "faithfulness": ratio(c["faithful"], c["atoms"]),
        "citation_recall": ratio(c["cited"], c["atoms"]),
        "citation_precision": ratio(c["useful"], c["cites"]),
        "completeness": ratio(c["covered"], c["facts"]),
        "grounded_coverage": ratio(c["grounded"], c["facts"]),
        "abstention": ratio(c["refused_correct"], c["expected_insufficient"]),
        "over_refusal": ratio(c["over_refused"], c["expected_answered"]),
        "behavior": ratio(c["behavior_ok"], n),
        "contradiction": ratio(c["conflicts"], c["atoms"]),
    }


def _records(obj, key):
    items = obj.get(key)
    require(isinstance(items, list) and all(isinstance(t, dict) for t in items), f"Invalid {key}")
    return items


def _named(value):
    return isinstance(value, str) and bool(value.strip())


def _ids(items):
    return isinstance(items, list) and all(map(_named, items)) and len(set(items)) == len(items)


def _claim_no(item, n):
    i = item.get("claim")
    require(type(i) is int and 1 <= i <= n, "Invalid claim index")
    return i


def _validate_links(claims, links):
    """Count citation uses by (claim, reference), not by distinct source or atom."""
    cites = {}
    for i, claim in enumerate(claims, 1):
        refs = [c.get("ref") for c in _records(claim, "citations")]
        require(_ids(refs), "Invalid or repeated reference within claim")
        cites[i] = set(refs)
    pending = {(i, ref) for i, refs in cites.items() for ref in refs}
    useful = set()
    for link in links:
        i = _claim_no(link, len(claims))
        ref = link.get("ref")
        require(_named(ref) and (i, ref) in pending, "Unknown or repeated citation vote")
        require(type(link.get("useful")) is bool, "Invalid usefulness vote")
        pending.remove((i, ref))
        if link["useful"]:
            useful.add(i)
    require(not pending, "Missing citation vote")
    return cites, useful


def _judge(atom, key):
    vote = atom.get(key)
    require(isinstance(vote, dict), f"Missing {key} vote")
    require(vote.get("label") in (CORRECTNESS if key == "correctness" else SUPPORT), f"Bad {key} vote")
    if key != "correctness":
        require(_ids(vote.get("refs")), f"Invalid {key} references")
    return vote["label"]


def _atoms(atoms, cites, useful, flags):
    votes = {}
    split = set()
    fully_cited = set()
    for atom in atoms:
        key = atom.get("id")
        require(_named(key) and key not in votes, "Invalid or duplicate atom ID")
        i = _claim_no(atom, len(cites))
        split.add(i)
        correct = _judge(atom, "correctness")
        context = _judge(atom, "context")
        citation = _judge(atom, "citation")
        require(set(atom["citation"]["refs"]) <= cites[i], "Atom uses an unsubmitted reference")
        votes[key] = (correct, context, citation)
        if citation == "supported":
            require(cites[i] and atom["citation"]["refs"], "Supported atom without a citation")
            fully_cited.add(i)
            if context != "supported":
                flags.append(f"{key} 的引文判为充分，完整上下文未判为充分。")
            if correct == "incorrect":
                flags.append(f"{key} 的引文判为充分，事实核验判为错误。")
        elif context == "supported":
            flags.append(f"{key} 在上下文中有依据，实际引用未充分支持。")
        if citation == "contradicted" or context == "contradicted":
            flags.append(f"{key} 存在与原文矛盾的判定，请核对原句。")
    require(split == cites.keys(), "Every claim needs an atom")
    for i in sorted(fully_cited - useful):
        flags.append(f"结论 {i} 有被引文充分支持的断言，却无有效引用。")
    return votes


def _facts(facts, votes, flags):
    require(facts and _ids([f.get("id") for f in facts]), "Missing or duplicate required facts")
    for fact in facts:
        fid = fact["id"]
        keys = fact.get("atoms")
        require(
            type(fact.get("available")) is bool and type(fact.get("covered")) is bool, "Bad fact labels"
        )
        require(
            _ids(keys) and set(keys) <= votes.keys() and bool(keys) == fact["covered"],
            "Bad fact mapping",
        )
        # Multiple atoms in a minimal support set are jointly required. Availability is a prior only.
        fact["grounded"] = fact["covered"] and all(
            votes[k][0] == "correct" and votes[k][2] == "supported" and votes[k][1] != "contradicted"
            for k in keys
        )
        if fact["covered"]:
            if not fact["available"]:
                flags.append(f"{fid} 被判覆盖，题卡未标出可用依据。")
            if any(votes[k][0] != "correct" for k in keys):
                flags.append(f"{fid} 被判覆盖，所依赖的断言未全部核验为正确。")
            if not fact["grounded"]:
                flags.append(f"{fid} 已覆盖，但未通过有据回答检查。")
    available = sum(f["available"] for f in facts)
    return "answered" if available == len(facts) else "partial" if available else "insufficient"


def score(row):
    """Return a copy with fact grounding, diagnostic flags, counts, and per-answer rates."""
    require(isinstance(row, dict) and isinstance(row.get("answer"), dict), "Bad quality record")
    result = deepcopy(row)
    answer = result["answer"]
    state, expected = answer.get("status"), result.get("expected")
    require(state in STATES and expected in STATES, "Unknown response state")
    claims = _records(answer, "claims")
    require(bool(claims) == (state != "insufficient"), "Response state conflicts with claims")
    atoms, links, facts = (_records(result, k) for k in ("atoms", "links", "facts"))
    flags = []
    cites, useful = _validate_links(claims, links)
    votes = _atoms(atoms, cites, useful, flags)
    require(_facts(facts, votes, flags) == expected, "Expected state does not match fact availability")
    if state != expected:
        flags.append("模型作答状态与标注的预期行为不一致。")
    if state == "answered" and not all(f["covered"] for f in facts):
        flags.append("模型声明已完整回答，仍有未覆盖的问点。")
    correct = Counter(v[0] for v in votes.values())
    counts = {
        "atoms": len(atoms),
        "claims": len(claims),
        "cites": len(links),
        "facts": len(facts),
        **{k: correct[k] for k in CORRECTNESS},
        "faithful": sum(ctx == "supported" for _, ctx, _ in votes.values()),
        "cited": sum(cite == "supported" for _, _, cite in votes.values()),
        "useful": sum(link["useful"] for link in links),
        "covered": sum(f["covered"] for f in facts),
        "grounded": sum(f["grounded"] for f in facts),
        "expected_insufficient": int(expected == "insufficient"),
        "refused_correct": int(expected == state == "insufficient"),
        "over_refused": int(expected == "answered" and state == "insufficient"),
        "expected_answered": int(expected == "answered"),
        "behavior_ok": int(state == expected),
        "conflicts": sum(ctx == "contradicted" for _, ctx, _ in votes.values()),
    }
    if any("matched_groups" in f for f in facts):
        counts["corroborated"] = sum(bool(f["grounded"] and f["matched_groups"]) for f in facts)
    result.update(counts=counts, metrics=_rates(counts, 1), flags=flags)
    return result


def aggregate(rows, arm):
    """Pool raw counts across answers. Atom, fact, citation and question denominators differ."""
    require(_named(arm), "Missing group name")
    counts = Counter()
    n = 0
    for row in rows:
        expected = score(row)["counts"]
        require(row.get("counts") == expected, "Stale or missing answer counts")
        counts.update(expected)
        n += 1
    require(n, "No answers to aggregate")
    return {"arm": arm, "n": n, "counts": dict(counts), "metrics": _rates(counts, n)}
