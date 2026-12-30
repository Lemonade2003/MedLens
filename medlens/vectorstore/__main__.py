"""python -m medlens.vectorstore build | check | view | query "..." """

import argparse

from .store import build, load_store
from .viewer import check_store, examples, render


def main():
    parser = argparse.ArgumentParser(description="MedLens local dense vector store")
    commands = parser.add_subparsers(dest="action", required=True)
    setup = commands.add_parser("build")
    setup.add_argument("--provider", choices=["cpu", "directml"], default="cpu")
    setup.add_argument("--batch-size", type=int, default=32)
    commands.add_parser("check")
    commands.add_parser("view")
    query = commands.add_parser("query")
    query.add_argument("text")
    query.add_argument("-k", type=int, default=5)
    args = parser.parse_args()
    if args.action == "query":
        if not args.text.strip() or not 1 <= args.k <= 100:
            parser.error("Provide nonempty text and k between 1 and 100")
        store = load_store()
        for rank, (doc, score) in enumerate(store.similarity_search_with_score(args.text, k=args.k), 1):
            print(f"\n{rank}. {score:.5f} | {doc.id} | {doc.metadata['locator']}")
            print(doc.page_content[:350])
        return
    if args.action == "build":
        build(args.provider, args.batch_size)
    verified = check_store()
    if args.action == "check":
        examples(*verified[:3])
    else:
        render(*verified)


if __name__ == "__main__":
    main()
