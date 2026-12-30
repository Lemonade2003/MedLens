"""Translate only public question text. Cache validated DeepSeek responses per question."""

import argparse

from medlens.llm import MODEL
from medlens.loading.base import DATA, encode, jsonl
from medlens.retrieval.cross_query import PROMPT, validate

from .files import rows
from .gateway import ask, parallel
from .rank_run import checked

ROOT = DATA / "benchmark/cross_v2"


def translate(question, *, cache_root=ROOT):
    """One API request, or load a cache entry keyed by model, prompt and question."""
    return ask(
        MODEL,
        PROMPT,
        encode({"question": question}),
        lambda r: validate(question, r),
        stage="translate",
        cache_root=cache_root,
        tokens=3072,
    )


def collect():
    queries = list(jsonl(checked("beir/queries.jsonl")))

    def one(q):
        result = translate(q["text"])
        print(q["_id"], result["english"], flush=True)
        return {"id": q["_id"], "text": q["text"], "model": MODEL, **result}

    result = parallel(queries, one, workers=4)
    rows(ROOT / "translations.jsonl", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--online", action="store_true", required=True)
    parser.parse_args()
    collect()
