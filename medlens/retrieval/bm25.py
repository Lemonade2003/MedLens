"""Offline MedLens BM25S index. Row numbers follow exactly the same input as FAISS."""

import json
import os
import tempfile
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import bm25s
import numpy as np
from langchain_core.documents import Document

from medlens.chunking.corpus import CHUNKS, read_inputs
from medlens.loading.base import DATA, checksum, encode, read_json, require

from .tokenizer import SYNONYMS, MedicalTokenizer

OUTPUT = DATA / "indexes/bm25"
PARAMS = {"method": "lucene", "k1": 1.2, "b": 0.75}
FILES = (
    "data.csc.index.npy",
    "indices.csc.index.npy",
    "indptr.csc.index.npy",
    "vocab.index.json",
    "params.index.json",
    "rows.json",
)


def tokenizer_version():
    files = (
        Path(__file__).with_name("tokenizer.py"),
        SYNONYMS / "concepts.jsonl",
        SYNONYMS / "aliases.jsonl",
    )
    return {"jieba": version("jieba"), **{f.name: checksum(f) for f in files}}


def fit(tokens):
    """Give tokens reproducible column IDs. Repeated tokens must reach BM25S intact."""
    require(tokens and all(tokens), "Empty corpus or empty token list")
    vocab = {t: i for i, t in enumerate(sorted({s for row in tokens for s in row}))}
    ids = [[vocab[t] for t in row] for row in tokens]
    engine = bm25s.BM25(**PARAMS)
    engine.index((ids, vocab), show_progress=False, create_empty_token=False)
    return engine


@dataclass
class Index:
    engine: bm25s.BM25
    docs: list[Document]
    tokenizer: MedicalTokenizer
    lengths: list[int]
    manifest: dict

    def postings(self, token):
        """Two views into a CSC column: row IDs and already weighted BM25 contributions."""
        s = self.engine.scores
        column = self.engine.vocab_dict.get(token)
        start, end = (0, 0) if column is None else s["indptr"][column : column + 2]
        return s["indices"][start:end], s["data"][start:end]

    def scores(self, tokens):
        known = [t for t in tokens if t in self.engine.vocab_dict]
        if not known:
            return np.zeros(len(self.docs), dtype=np.float32)
        return self.engine.get_scores(known)


def _reload(folder, docs, digest, tokenizer):
    m = read_json(folder / "manifest.json")
    require(m["input_sha256"] == digest, "Chunk snapshot changed. Run bm25 again.")
    require(m["tokenizer"] == tokenizer_version(), "Tokenizer changed. Run bm25 again.")
    require(m["runtime"]["bm25s"] == version("bm25s"), "BM25S version changed")
    require(m["params"] == PARAMS, "BM25 parameters changed. Rebuild the index.")
    for name in FILES:
        require(checksum(folder / name) == m["files"][name]["sha256"], "Changed file: " + name)
    rows = read_json(folder / "rows.json")
    require([d.id for d in docs] == [r["id"] for r in rows], "Chunk row mapping changed")
    lengths = [r["dl"] for r in rows]
    stats = m["stats"]
    require(min(lengths) > 0 and sum(lengths) == stats["tokens"], "Invalid lengths")
    engine = bm25s.BM25.load(str(folder), load_corpus=False, allow_pickle=False, show_progress=False)
    require(all(getattr(engine, k) == v for k, v in PARAMS.items()), "Unexpected BM25 parameters")
    s = engine.scores
    require(len(docs) == s["num_docs"] == stats["chunks"], "Document count mismatch")
    n = stats["vocabulary"]
    require(sorted(engine.vocab_dict.values()) == list(range(n)), "Bad vocabulary IDs")
    ptr, ids, values = s["indptr"], s["indices"], s["data"]
    require(len(ptr) == n + 1 and ptr[0] == 0 and np.all(np.diff(ptr) > 0), "Invalid CSC offsets")
    require(len(ids) == len(values) == ptr[-1] == stats["nnz"], "Invalid CSC size")
    require(ids.min() >= 0 and ids.max() < len(docs), "Invalid posting row")
    require(np.isfinite(values).all() and values.min() > 0, "Invalid BM25 weights")
    return Index(engine, docs, tokenizer, lengths, m)


def load_index(folder=OUTPUT):
    docs, digest = read_inputs()
    return _reload(Path(folder), docs, digest, MedicalTokenizer())


def build():
    docs, digest = read_inputs()
    spec = tokenizer_version()
    start = time.perf_counter()
    tokenizer = MedicalTokenizer()
    tokens = [tokenizer(d.page_content) for d in docs]
    lengths = list(map(len, tokens))
    tokenized = time.perf_counter()
    engine = fit(tokens)
    built = time.perf_counter()
    stats = {
        **PARAMS,
        "chunks": len(docs),
        "tokens": sum(lengths),
        "avgdl": sum(lengths) / len(docs),
        "vocabulary": len(engine.vocab_dict),
        "nnz": len(engine.scores["data"]),
        "build_seconds": round(built - start, 3),
        "tokenize_seconds": round(tokenized - start, 3),
        "index_seconds": round(built - tokenized, 3),
    }
    with tempfile.TemporaryDirectory(dir=DATA, prefix=".bm25-") as tmp:
        stage = Path(tmp)
        engine.save(str(stage), show_progress=False, allow_pickle=False)
        rows = [{"id": d.id, "dl": dl} for d, dl in zip(docs, lengths, strict=True)]
        (stage / "rows.json").write_text(encode(rows), encoding="utf8")
        files = {f: {"sha256": checksum(stage / f), "bytes": (stage / f).stat().st_size} for f in FILES}
        stats["index_bytes"] = sum(f["bytes"] for f in files.values())
        manifest = {
            "created_utc": datetime.now(UTC).isoformat(),
            "input": str(CHUNKS.relative_to(DATA.parent).as_posix()),
            "input_sha256": digest,
            "tokenizer": spec,
            "params": PARAMS,
            "stats": stats,
            "files": files,
            "runtime": {p: version(p) for p in ("bm25s", "numpy", "langchain-core")},
        }
        (stage / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )
        reloaded = _reload(stage, docs, digest, tokenizer)
        require(reloaded.engine.vocab_dict == engine.vocab_dict, "Reloaded vocabulary differs")
        for k in ("data", "indices", "indptr"):
            require(np.array_equal(engine.scores[k], reloaded.engine.scores[k]), "Reload failed: " + k)
        require(checksum(CHUNKS) == digest, "Source changed during build")
        OUTPUT.mkdir(parents=True, exist_ok=True)
        for name in (*FILES, "manifest.json"):
            os.replace(stage / name, OUTPUT / name)
    print(encode(stats))
    return stats
