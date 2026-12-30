"""Supplemental J0 probes. Keep actual multi-atom replays separate from the clean synthetic tasks."""

import argparse
from functools import partial

from medlens.loading.base import checksum, read_json, require

from .gateway import parallel
from .judge_bench import OUT, suite
from .judge_run import Ledger, entailed
from .quality_judge import citation_sets, dataset, link_votes, support

PRIOR = OUT.parent / "quality18/results.json"
PIN = "9804d0bf4ddac95627ac7f7189af804b8f414d92e855a9542c3d38fd0a4ed55e"


def batching(ledger, workers):
    require(checksum(PRIOR) == PIN, "Changed original P06 experiment")
    row = next(q for q in read_json(PRIOR)["topics"] if q["id"] == "P06")["arms"]["B"]
    job = next(j for j in dataset() if j["id"] == "P06" and j["arm"] == "B")
    atoms = {a["id"]: a for a in row["atoms"]}
    require([a["id"] for a in row["atoms"]] == [f"U{i}" for i in range(1, 7)], "P06 atoms changed")
    require(
        all([c["ref"] for c in cl["citations"]] == ["S1.6"] for cl in job["answer"]["claims"]),
        "Citation mismatch",
    )
    batches = ["1", "6", "16", "61", "123", "456", "321", "654"]

    def one(order):
        units = [atoms["U" + n] for n in order]
        votes, h = support(ledger, job, units, ("S1.6",), "batch")
        if order in ("123", "456"):
            require(h in {s["sha256"] for s in row["subsets"]}, "Exact replay mismatch")
        return {"order": order, "request": h, "votes": votes}

    return {
        "qid": "P06",
        "arm": "B",
        "expected_for_U1_and_U6": "unsupported",
        "ref": "S1.6",
        "quote": job["answer"]["claims"][0]["citations"][0]["quote"],
        "original": [
            {"id": a["id"], "text": a["text"], "prior": a["citation"]["label"]} for a in row["atoms"]
        ],
        "results": parallel(batches, one, workers=workers),
    }


def attribution(ledger, r):
    sets = {}
    records = []
    for refs in citation_sets({"citations": r["evidence"]}):
        view = {**r, "refs": list(refs), "evidence": [s for s in r["evidence"] if s["ref"] in refs]}
        vote, h = entailed(ledger, view, "citation")
        sets[refs] = {"U1": vote}
        records.append({"refs": list(refs), "vote": vote, "digest": h})
    links, flags = link_votes(1, [{"id": "U1"}], sets)
    return {
        "id": r["id"],
        "expected_useless": "S99.1",
        "rejected": not next(i["useful"] for i in links if i["ref"] == "S99.1"),
        "subsets": records,
        "links": links,
        "flags": flags,
    }


def probes(ledger, workers, batch_only=False):
    result = {"real_p06": batching(ledger, workers)}
    if not batch_only:
        cases = [r for r in suite()[0] if r["kind"] == "extra"]
        result["extra"] = parallel(cases, partial(attribution, ledger), workers=workers)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--online", action="store_true")
    cli.add_argument("--batch-only", action="store_true")
    opt = cli.parse_args()
    ledger = Ledger(opt.online)
    probes(ledger, 2, opt.batch_only)
    print("Supplemental checks", len(ledger.paths))
