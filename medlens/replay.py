"""Offline evaluation of frozen retrieval, compression and judge records (no API or weights)."""

import argparse
from pathlib import Path

from langchain_core.documents import Document

from medlens.benchmark import rank_metrics
from medlens.benchmark.judge_metrics import summarize
from medlens.loading.base import encode, jsonl, require
from medlens.retrieval.bilingual_rerank import orders
from medlens.retrieval.multilingual import fuse_multi

EXAMPLES = Path(__file__).resolve().parents[1] / "examples/offline"


def rankings(case):
    """Recompute RRF before aligning the cached reranker logits. Never use grades to rank."""
    r = case["routes"]
    require(set(r) == {"zh_dense", "en_dense", "zh_bm25", "en_bm25"}, "Missing route")
    inputs = {k: [Document(id=i, page_content="") for i in ids] for k, ids in r.items()}
    fused = fuse_multi(inputs, k=10, c=60)
    ids = [d.id for d in fused]
    require(ids == case["candidates"], "RRF order differs from cached input in " + case["id"])
    languages = ["en" if i in case["english"] else "zh" for i in ids]
    reranked = orders(ids, languages, case["zh"], case["en"])
    return {
        "bm25": r["zh_bm25"],
        "dense": r["zh_dense"],
        "rrf": ids,
        "zh": reranked["zh"],
        "en": reranked["en"],
    }


def replay(folder=EXAMPLES, k=5, topic=None):
    tests = list(jsonl(folder / "retrieval.jsonl"))
    require(
        {x["id"] for x in tests} == {f"T{n:02d}" for n in range(1, 31)} and len(tests) == 30,
        "Expected 30 tests",
    )
    methods = {}
    selected = None
    for q in tests:
        order = rankings(q)
        for method, items in order.items():
            scores = rank_metrics.evaluate(items, q["grades"], set(q["english"]), k)
            methods.setdefault(method, []).append(scores)
        if topic == q["id"]:
            selected = {
                m: [{"chunk": i, "grade": q["grades"][i]} for i in v[:k]] for m, v in order.items()
            }
    require(topic is None or selected is not None, "Use T01 to T30")
    counts = list(jsonl(folder / "compression.jsonl"))
    c = {key: sum(s[key] for s in counts) for key in ["original", "tokens", "direct", "kept", "covered"]}
    c.update(
        questions=len(counts), savings=1 - c["tokens"] / c["original"], retention=c["kept"] / c["direct"]
    )
    labels = [{**row, "truth": None, "repeats": []} for row in jsonl(folder / "judge.jsonl")]
    judge = summarize(labels, [], rounds=0)
    return {
        "k": k,
        "test_questions": len(tests),
        "retrieval": {m: rank_metrics.aggregate(v) for m, v in methods.items()},
        "compression": c,
        "dev_judge": judge["headline"],
        "judgments_excluded": judge["review"],
        "topic": topic,
        "trace": selected,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--k", type=int, choices=range(1, 11), default=5)
    cli.add_argument("--topic", choices=[f"T{n:02d}" for n in range(1, 31)])
    cli.add_argument("--json", action="store_true")
    opts = cli.parse_args()
    r = replay(k=opts.k, topic=opts.topic)
    if opts.json:
        print(encode(r))
        return
    print(f"MedLens | frozen ranks and logits | {r['test_questions']} test questions | k={opts.k}")
    print("Method           Hit    Recall     MRR    nDCG")
    for method, m in r["retrieval"].items():
        print(f"{method:12} {m['hit']:7.2%}   {m['recall']:7.2%}  {m['mrr']:.4f}  {m['ndcg']:.4f}")
    if opts.topic:
        print(opts.topic, "rank order (local ID:relevance, 2=direct)")
        for method, chain in r["trace"].items():
            print(f"{method:12}", " ".join(f"{v['chunk']}:{v['grade']}" for v in chain))
    c, j = r["compression"], r["dev_judge"]
    print(
        f"Compression (50q): {c['original']} -> {c['tokens']} body tokens (-{c['savings']:.2%}); {c['kept']}/{c['direct']} retained"
    )
    print(
        f"J0 (dev, n={j['n']}): {j['tp']}/{j['pairs']} errors detected; binary F1 {j['f1']:.2%}; 4-class macro-F1 {j['macro_f1']:.2%}"
    )


if __name__ == "__main__":
    main()
