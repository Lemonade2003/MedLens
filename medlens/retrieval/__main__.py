"""Inspect one query or smoke-test every indexable document without building an index."""

import argparse
import json
from collections import Counter

from .tokenizer import ROOT, MedicalTokenizer


def check(tokenizer):
    from medlens.loading.base import checksum, jsonl, read_json, require

    path = ROOT / "data/chunks/indexable.jsonl"
    summary = read_json(path.with_name("summary.json"))
    require(checksum(path) == summary["output_sha256"][path.name], "Run chunk-check before tokenizing")
    languages = Counter()
    counts = Counter()
    for row in jsonl(path):
        tokens = tokenizer(row["page_content"])
        require(tokens and all(t and not t.isspace() for t in tokens), row["id"])
        languages[row["metadata"]["language"]] += 1
        counts.update(tokens)
    require(languages.total() == summary["candidate_audit"]["eligible"] > 0, "Unexpected chunk count")
    return {
        "chunks": languages.total(),
        "languages": languages,
        "chinese_terms": len(tokenizer.terms),
        "tokens": counts.total(),
        "vocabulary": len(counts),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true")
    action.add_argument("query", nargs="?")
    args = parser.parse_args()
    tokenizer = MedicalTokenizer()
    result = check(tokenizer) if args.check else tokenizer(args.query)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
