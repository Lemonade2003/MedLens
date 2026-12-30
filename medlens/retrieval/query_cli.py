"""API probe, query inspection, independent routes, rank fusion and local reranking."""

import argparse
import json
from time import perf_counter

from medlens.llm import MODEL

from .query import build_query

PROBE = "根据 MedlinePlus 的资料，CEA 检测有什么用途？"


def _options():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    for command in ("build", "search", "rrf", "rerank"):
        p = sub.add_parser(command)
        p.add_argument("question")
        p.add_argument("--no-expand", action="store_true")
        p.add_argument("--offline", action="store_true", help="Use the original question without API")
        if command != "build":
            p.add_argument("-k", type=int, default=10 if command == "rrf" else 5)
        if command in ("rrf", "rerank"):
            p.add_argument("--recall-k", type=int)
            p.add_argument("--rrf-c", type=int, default=60)
        if command == "rerank":
            p.add_argument("--fusion-k", type=int)
    return ap


def _row(doc, name):
    meta = doc.metadata
    row = {
        "rank": meta[name]["rank"],
        "score": meta[name]["score"],
        "id": doc.id,
        "collection": meta["collection"],
        "source_id": meta["source_id"],
        "language": meta["language"],
        "locator": meta["locator"],
        "preview": doc.page_content[:220],
    }
    if name in ("rrf", "rerank"):
        row["stages"] = {key: meta[key] for key in ("bm25", "faiss", "rrf", "rerank") if key in meta}
    return row


def _hybrid(args):
    from .hybrid import MedicalHybridRetriever

    recall = args.recall_k if args.recall_k is not None else max(10, args.k)
    fusion = getattr(args, "fusion_k", None)
    if fusion is None:
        fusion = min(2 * recall, max(10, args.k))
    return MedicalHybridRetriever(
        stage=args.command,
        recall_k=recall,
        fusion_k=fusion,
        k=args.k,
        c=args.rrf_c,
        offline=args.offline,
        expand=not args.no_expand,
    )


def run(args):
    probe = args.command == "check"
    if args.command == "search" and not 1 <= args.k <= 100:
        raise ValueError("k 必须在 1 到 100 之间。")
    # Validate budgets before invoking the online parser. Index and ONNX loading are lazy.
    hybrid = _hybrid(args) if args.command in ("rrf", "rerank") else None
    start = perf_counter()
    plan = build_query(
        PROBE if probe else args.question,
        expand=probe or not args.no_expand,
        offline=not probe and args.offline,
    )
    result = {
        "model": None if plan.mode == "original" else MODEL,
        "build_seconds": round(perf_counter() - start, 3),
        "query": plan.model_dump(exclude_none=True),
    }
    if probe:
        if plan.mode != "structured":
            raise ValueError(f"{MODEL} 未完成结构化解析，原因 {plan.fallback_reason}")
        ok = (
            any(e.original.casefold() == "cea" for e in plan.entities)
            and "purpose" in plan.intents
            and plan.filters == {"collection": "medlineplus"}
        )
        if not ok:
            raise ValueError("模型已返回结构化结果，但未通过 CEA 用途及来源检查。")
        result["check"] = "passed"
    if args.command == "search":
        from .routes import retrieve

        routes = retrieve(plan, k=args.k)
        result["results"] = {name: [_row(doc, name) for doc in docs] for name, docs in routes.items()}
    if hybrid is not None:
        start = perf_counter()
        docs = hybrid.search(plan)
        result["ranking"] = {
            "stage": hybrid.stage,
            "recall_k": hybrid.recall_k,
            "rrf_c": hybrid.c,
            "fusion_k": hybrid.candidate_limit,
            "top_k": hybrid.k,
            "search_seconds": round(perf_counter() - start, 3),
        }
        if hybrid.stage == "rerank":
            from .rerank import MODEL as RERANK_MODEL

            result["ranking"]["reranker"] = RERANK_MODEL
        result["results"] = {hybrid.stage: [_row(doc, hybrid.stage) for doc in docs]}
    return result


def main():
    ap = _options()
    args = ap.parse_args()
    try:
        result = run(args)
    except ValueError as exc:
        ap.error(str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
