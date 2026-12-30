"""Build and verify the J0 report entirely offline. Holdout is separately sealed, never scored."""

import argparse
import json
from collections import Counter
from pathlib import Path

from medlens.loading.base import checksum, encode, require, sha

from .files import write
from .judge_bench import ACTIVE, HERE, OUT, PINS, suite
from .judge_metrics import report, verdict
from .judge_probes import PIN, PRIOR, probes
from .judge_run import QWEN, Ledger, run
from .rank_eval import csv_text

FREEZE = {
    False: (
        "25f31b3f162fd391ee268d7eabe73957b105ac816147f5c0e6f6922192a12ceb",
        "0df808e90db64808e34ce2b8c31f502552eff868e02ff3ea0e830caf3cc02020",
    ),
    True: (
        "ce0a7cd163ae9c5bd9d97e69e5cb37b565508f55682a091da6f7949186502da6",
        "ed407738cc91b9c16a9f7605a5243503c6c4369b31539194865c104c4cab5b25",
    ),
}


def pretty(obj):
    return json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def freeze():
    files = {}
    ids = set()
    spans = set()
    stats = {}
    for held in (False, True):
        examples, beh = suite(held)
        digests = tuple(sha(encode(x).encode()) for x in (examples, beh))
        require(digests == FREEZE[held], "Benchmark fingerprint changed")
        qids = {r["qid"] for r in examples}
        refs = {s["span"].split("@")[0] for r in examples + beh for s in r["evidence"]}
        require(not ids & qids and not spans & refs, "Shared questions or citation chunks")
        spans.update(refs)
        ids.update(qids)
        for part in sorted({r["split"] for r in examples}):
            section = {}
            for key, items in (("atomic", examples), ("behavior", beh)):
                rows = [r for r in items if r["split"] == part]
                files[f"benchmark/{part}/{key}.jsonl"] = "".join(encode(r) + "\n" for r in rows)
                section[key] = len(rows)
            section["questions"] = len({r["qid"] for r in examples if r["split"] == part})
            stats[part] = section
    require(len(ids) == 50 and stats["holdout"]["questions"] == 27, "Split drift")
    return files, stats


def table(rows):
    return csv_text([{k: " ".join(v) if isinstance(v, list) else v for k, v in s.items()} for s in rows])


def tabulate(rows, beh):
    cols = (
        "id",
        "qid",
        "split",
        "tier",
        "kind",
        "type_name",
        "claim",
        "expected",
        "predicted",
        "reason",
        "rationale",
        "base",
        "fid",
        "gid",
        "refs",
        "used",
        "repeats",
        "support_call",
    )
    details = []
    for r in rows:
        d = {k: r[k] for k in cols}
        d.update(
            binary=verdict(r["expected"], r["predicted"]) if r["tier"] != "review" else "review",
            truth_expected=(r["truth"] or {}).get("expected"),
            truth_observed=(r["truth"] or {}).get("predicted"),
            truth_reason=(r["truth"] or {}).get("reason"),
        )
        details.append(d)
    bad = [
        r
        for r in details
        if r["expected"] != r["predicted"]
        or r["tier"] == "review"
        or r["truth_expected"] != r["truth_observed"]
        or len(set(r["repeats"])) > 1
    ]
    keys = (
        "id",
        "qid",
        "split",
        "kind",
        "expected",
        "actual",
        "status_match",
        "covered",
        "predicted",
        "available",
        "missing",
        "excess",
        "reason",
        "reference_call",
    )
    return {
        "cases.csv": table(details),
        "errors.csv": table(bad),
        "behavior.csv": table([{k: r[k] for k in keys} for r in beh]),
    }


def compile_all(bench_only=False):
    files, stats = freeze()
    if bench_only:
        return files
    ledger = Ledger()
    rows, beh = run(ledger, 4, "active")
    audit = probes(ledger, 4)
    stats_j0 = report(rows, beh)
    logs = ledger.logs()
    require(all(r["split"] in ACTIVE for r in rows + beh), "No held-out output")
    data = {
        "judge": QWEN,
        "counts": {k: x["atomic"] for k, x in stats.items()},
        "rows": rows,
        "behavior": beh,
        "metrics": stats_j0,
        "probes": audit,
    }
    tpl = (HERE / "judge_view.html").read_text("utf8")
    require(tpl.count("__JUDGE_DATA__") == 1, "Template")
    files.update(tabulate(rows, beh))
    files.update(
        {
            "results.json": encode(data) + "\n",
            "metrics.json": pretty(stats_j0),
            "probes.json": pretty(audit),
            "calls.csv": csv_text(logs),
            "index.html": tpl.replace("__JUDGE_DATA__", encode(data).replace("<", r"\u003c")),
        }
    )
    manifest = {
        "version": "J0.1",
        "model": QWEN,
        "temperature": 0,
        "thinking": False,
        "calibrated": False,
        "evaluation": "fixed atoms and local quote sets, no sampled generation",
        "splits": stats,
        "evaluated": list(ACTIVE),
        "holdout_scored": False,
        "cache_records": len(logs),
        "by_stage": dict(Counter(r["stage"] for r in logs)),
        "retries_in_valid_records": sum(r["retries"] for r in logs),
        "pinned": {p.name: h for p, h in {**PINS, PRIOR: PIN}.items()},
        "modules": {
            k: checksum(HERE / k)
            for k in [
                "judge_bench.py",
                "judge_dev.json",
                "judge_holdout.json",
                "judge_run.py",
                "judge_probes.py",
                "judge_metrics.py",
                "judge_view.html",
                Path(__file__).name,
            ]
        },
        "bootstrap": {"unit": "question_id", "rounds": 2000, "seed": 20261230, "split": "dev"},
        "sha256": {k: sha(v.encode()) for k, v in files.items()},
    }
    files["manifest.json"] = pretty(manifest)
    for k, v in stats_j0.items():
        print(k, v["headline"])
    print("Validated records", manifest["by_stage"])
    return files


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--bench-only", action="store_true")
    opt = p.parse_args()
    files = compile_all(opt.bench_only)
    for k, v in files.items():
        out = OUT / k
        if opt.check:
            require(out.read_bytes() == v.encode(), "Stale " + k)
        else:
            write(out, v)
    print("Checked" if opt.check else "Saved", len(files), "files")


if __name__ == "__main__":
    main()
