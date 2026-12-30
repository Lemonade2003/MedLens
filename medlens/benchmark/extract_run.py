"""Run the same source-level prompt protocol over frozen A, B and C candidates."""

from pathlib import Path
from time import perf_counter

from medlens.loading.base import DATA, checksum, encode, read_json, require
from medlens.qa.context import MAX_CHARS
from medlens.qa.extract import Extractor, bodies, message
from medlens.retrieval.rerank import HASHES

from .files import CORPUS_SHA, corpus, save, write

ROOT = DATA / "benchmark/extract50"
WORK = ROOT / "work"
MMR = DATA / "benchmark/mmr50"
GROUPS = {"A": (1.0, False), "B": (1.0, True), "C": (0.75, True)}
SIX = ("P02", "P16", "T13", "T21", "T26", "P06")


def inputs():
    manifest = read_json(MMR / "manifest.json")
    require(
        checksum(MMR / "results.json") == manifest["sha256"]["results.json"]
        and manifest["corpus"] == CORPUS_SHA,
        "Frozen input changed",
    )
    return read_json(MMR / "results.json")


def batch(data, q, docs, arm):
    weight, _ = GROUPS[arm]
    ranks = q["results"][data["weights"].index(weight)]["top"]
    hits = []
    for n, i in enumerate(ranks, 1):
        row = q["docs"][i - 1]
        d = docs[row["id"]]
        require(row["text"] == d.page_content, "Mismatch between frozen and live corpus")
        m = {**d.metadata, "rerank": {"rank": i, "score": row["logit"]}}
        if arm == "C":
            m["mmr"] = {"rank": n, "lambda": weight}
        hits.append(d.model_copy(update={"metadata": m}))
    return hits


def source_file(q, arm):
    return WORK / "contexts" / f"{q}_{arm}.json"


def configuration():
    return {
        "mmr": checksum(MMR / "results.json"),
        "corpus": CORPUS_SHA,
        "extractor": checksum(Path(__file__).parents[1] / "qa/extract.py"),
        "model": HASHES,
        "groups": {k: list(v) for k, v in GROUPS.items()},
    }


def run():
    config = configuration()
    data = inputs()
    docs = corpus()
    ex = Extractor()
    bodies("loaded")
    bodies("cleaned")
    # Exclude lazy model initialization; do not reuse selection outputs between arms.
    ex.scorer.score("检验项目", ["检验项目名称"])
    timings = []
    hashes = {}
    for k, q in enumerate(data["topics"]):
        # Rotate order to distribute cold file reads and scheduling effects.
        for arm in ("ABC", "BCA", "CAB")[k % 3]:
            hits = batch(data, q, docs, arm)
            start = perf_counter()
            ctx = ex.build(q["question"], hits, compress=GROUPS[arm][1])
            ms = round((perf_counter() - start) * 1000, 3)
            timings.append({"id": q["id"], "arm": arm, "ms": ms})
            require(len(ctx["sources"]) == len(hits), "Unexpected budget truncation " + q["id"])
            path = source_file(q["id"], arm)
            write(path, encode(ctx) + "\n")
            hashes[path.name] = checksum(path)
        print(q["id"], "done", "[ms]", [round(t["ms"]) for t in timings[-3:]], flush=True)
    require(len(hashes) == 150, "Incomplete experiment")
    require(config == configuration(), "Extractor changed during run")
    save(WORK / "run.json", {"config": config, "hashes": hashes, "timings": timings})


def frozen():
    run = read_json(WORK / "run.json")
    require(run["config"] == configuration(), "Compression inputs changed")
    return run


def context(run, key, arm):
    path = source_file(key, arm)
    require(checksum(path) == run["hashes"][path.name], "Changed packet")
    ctx = read_json(path)
    if arm == "C":
        align(ctx, context(run, key, "B"))
    return ctx


def align(ctx, reference):
    """Control batching effects by freezing the same within-chunk selection across B and C."""
    require(ctx["question"] == reference["question"], "Mismatched queries")
    shared = {s["id"]: s for s in reference["sources"]}
    for s in ctx["sources"]:
        if s["id"] not in shared:
            continue
        b = shared[s["id"]]
        require((s["raw"], s["header"]) == (b["raw"], b["header"]), "Mismatched common chunk")
        s["batch_changed"] = [p["no"] for p in s["spans"]] != [p["no"] for p in b["spans"]]
        s["spans"] = [{**p, "ref": f"{s['ref']}.{p['no']}"} for p in b["spans"]]
        s.update(tokens=b["tokens"], policy=b["policy"])
    ctx["prompt"] = message(ctx["question"], ctx["sources"])
    ctx["context_chars"] = len(ctx["prompt"])
    require(ctx["context_chars"] <= MAX_CHARS, "Aligned packet too long")


if __name__ == "__main__":
    run()
