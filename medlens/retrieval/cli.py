"""Offline BM25 commands, separate from the simple tokenizer preview."""

import argparse

from .bm25 import build
from .comparison import check, render
from .retriever import MedicalBM25Retriever


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("build", "check", "view"):
        commands.add_parser(name)
    query = commands.add_parser("query")
    query.add_argument("-k", type=int, default=10)
    query.add_argument("text")
    args = parser.parse_args()
    if args.action != "query":
        {"build": build, "check": check, "view": render}[args.action]()
        return
    if not 1 <= args.k <= 100:
        parser.error("k must be between 1 and 100")
    retriever = MedicalBM25Retriever.from_local(k=args.k)
    docs = retriever.invoke(args.text)
    if not docs:
        print("未命中任何索引词项。")
    for doc in docs:
        m = doc.metadata
        info = m["bm25"]
        print(f"\n{info['rank']}. {info['score']:.6f} | {doc.id} | {m['locator']}")
        print(" · ".join(f"{t} {s:.4f}" for t, s in info["terms"].items()))
        print(doc.page_content[:350])


if __name__ == "__main__":
    main()
