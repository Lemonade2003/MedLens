"""File contracts and checks against the exact retrieval snapshot."""

import json
from collections import Counter
from pathlib import Path

from medlens.chunking.corpus import read_inputs
from medlens.loading.base import DATA, checksum, encode, jsonl, require

OUT = DATA / "benchmark/pilot_v1"
SEEDS = Path(__file__).with_name("seeds.jsonl")
CORPUS_SHA = "3beb70924582cae7c19c41f27d6bc14b45091104a0cdc891a485c38daadab2a3"


def corpus():
    docs, fingerprint = read_inputs()
    require(fingerprint == CORPUS_SHA and len(docs) == 5786, "Corpus differs from the pilot snapshot")
    return {d.id: d for d in docs}


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text, encoding="utf8", newline="\n")
    temp.replace(path)


def save(path, obj):
    write(path, json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def rows(path, values):
    write(path, "".join(encode(v) + "\n" for v in values))


def records(filename):
    return list(jsonl(OUT / filename))


def seeds():
    items = list(jsonl(SEEDS))
    require(len(items) == 30 == len({q["id"] for q in items}), "Expected 30 unique questions")
    require(Counter(i["mode"] for i in items) == {"context": 21, "scenario": 9}, "Seed allocation")
    return items


def hashes(paths):
    return {str(p.relative_to(OUT).as_posix()): checksum(p) for p in paths}
