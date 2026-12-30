"""J0 baseline. Re-use the previous, pinned reference and support judgments at the atomic boundary."""

import argparse
import threading
from collections import defaultdict
from functools import partial

from medlens.loading.base import checksum, encode, read_json, require, sha

from .gateway import QWEN, ask, parallel
from .judge_bench import ACTIVE, OUT, behavior, records, split
from .quality_judge import SUPPORT, TRUTH, reference, support


class Ledger:
    """Compatible with quality_judge.Judge. Replicates have separate namespaces, identical payloads."""

    def __init__(self, online=False):
        self.online = online
        self.locks = defaultdict(threading.Lock)
        self.paths = {}

    def run(self, stage, system, data, validate, tokens=3072):
        require(system in (SUPPORT, TRUTH) and tokens == 3072, "J0 prompt changed")
        expected = {"question", "atoms", "reference" if system == TRUTH else "evidence"}
        require(data.keys() == expected, "Unexpected scoring fields")
        body = encode(data)
        payload = {
            "model": QWEN,
            "temperature": 0,
            "stream": False,
            "max_tokens": tokens,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": body}],
            "chat_template_kwargs": {"enable_thinking": False},
        }
        key = sha(encode(payload).encode())
        path = OUT / "work" / stage / (key + ".json")
        with self.locks[stage, key]:
            if not path.is_file():
                require(self.online, "Missing J0 record " + stage + "/" + key[:10])
                ask(QWEN, system, body, validate, stage=stage, tokens=tokens, retries=3, cache_root=OUT)
            packet = read_json(path)
            require(packet["request_sha256"] == key and packet["model"] == QWEN, "Wrong request")
            self.paths[stage, key] = path
            return validate(packet["response"]), key

    def logs(self):
        return [
            {
                "stage": stage,
                "digest": key,
                "sha256": checksum(path),
                "seconds": read_json(path)["seconds"],
                "retries": len(read_json(path)["retries"]),
            }
            for (stage, key), path in sorted(self.paths.items())
        ]


def check_scope(row):
    require(row["split"] in ACTIVE and split(row["qid"]) == row["split"], "Holdout is excluded in J0")


def truth(ledger, card, claims):
    require(split(card["id"]) in ACTIVE, "No holdout access")
    atoms = [{"id": f"U{i}", "text": s} for i, s in enumerate(claims, 1)]
    return reference(ledger, {"question": card["question"], "card": card, "atoms": atoms})


def scenario(ledger, cards, r):
    check_scope(r)
    (votes, matched), key = truth(ledger, cards[r["qid"]], r["claims"])
    detected = [f for f in r["covered"] if matched[f]["covered"]]
    predicted = sorted([f for f, s in matched.items() if s["covered"]])
    return {
        **r,
        "predicted": predicted,
        "reference_call": key,
        "coverage_judgments": matched,
        "votes": votes,
        "status_match": r["expected"] == r["actual"],
        "missing": sorted(set(r["available"]) - set(r["covered"])),
        "excess": sorted(set(r["covered"]) - set(r["available"])),
        "hits": len(detected),
    }


def entailed(ledger, r, stage):
    check_scope(r)
    atoms = [{"id": "U1", "text": r["claim"]}]
    context = [
        {
            "source": s["source"],
            "title": s["title"],
            "heading": s["heading"],
            "spans": {s["ref"]: s["text"]},
        }
        for s in r["evidence"]
    ]
    votes, h = support(
        ledger, {"question": r["question"], "context": context}, atoms, tuple(r["refs"]), stage
    )
    return votes["U1"], h


def evaluate(ledger, cards, r):
    check_scope(r)
    vote, h = entailed(ledger, r, "citation")
    ref = None
    if r["truth_label"]:
        (votes, _), ref_h = truth(ledger, cards[r["qid"]], [r["claim"]])
        ref = {
            "predicted": votes["U1"]["label"],
            "reason": votes["U1"]["reason"],
            "expected": r["truth_label"],
            "digest": ref_h,
        }
    reruns = [entailed(ledger, r, f"independent_{i}") for i in range(2, r["trials"] + 1)]
    return {
        **r,
        "predicted": vote["label"],
        "rationale": vote["reason"],
        "used": vote["refs"],
        "support_call": h,
        "truth": ref,
        "repeats": [vote["label"]] + [v["label"] for v, _ in reruns] if reruns else [],
        "replicates": [{"digest": k, **v} for v, k in reruns],
    }


def run(ledger, workers, scope):
    cards = records()
    fn = partial(scenario, ledger, cards)
    items = [s for q, c in cards.items() if split(q) in ACTIVE for s in behavior(c)]
    if scope == "probe":
        parallel([next(s for s in items if s["claims"])], fn, workers=1)
        return
    if scope == "behavior":
        return parallel(items, fn, workers=workers)
    from .judge_bench import suite

    rows, beh = suite(False)
    require(items == beh, "Behavior set changed")
    outputs = parallel(rows, partial(evaluate, ledger, cards), workers=workers)
    return outputs, parallel(beh, fn, workers=workers)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--online", action="store_true")
    cli.add_argument("--workers", type=int, choices=range(1, 6), default=4)
    cli.add_argument("--scope", choices=("probe", "behavior", "active"), default="active")
    opt = cli.parse_args()
    ledger = Ledger(opt.online)
    run(ledger, opt.workers, opt.scope)
    print("J0 validated", len(ledger.paths))
