"""Build and reload the project-owned LangChain FAISS snapshot."""

import json
import os
import tempfile
import time
from collections import Counter
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import faiss
import numpy as np
import onnxruntime as ort
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document

from medlens.chunking.corpus import CHUNKS, read_inputs
from medlens.loading.base import DATA, checksum, read_json, require

from .embeddings import DIM, MODEL, BGEEmbeddings

OUTPUT = DATA / "indexes/faiss"
STRATEGY = DistanceStrategy.MAX_INNER_PRODUCT
FILES = ("index.faiss", "index.pkl")


def create_store(docs, embeddings):
    return FAISS.from_documents(
        docs, embeddings, ids=[doc.id for doc in docs], distance_strategy=STRATEGY
    )


def validate(store, docs):
    index = store.index
    n = len(docs)
    require(
        isinstance(index, faiss.IndexFlatIP) and index.metric_type == faiss.METRIC_INNER_PRODUCT,
        "Expected exact inner-product index",
    )
    require(index.d == DIM and index.ntotal == n == len(store.index_to_docstore_id), "Dimension/count")
    for i, doc in enumerate(docs):
        key = store.index_to_docstore_id[i]
        saved = store.docstore.search(key)
        require(key == doc.id and isinstance(saved, Document) and saved.id == key, f"Wrong ID at {i}")
        require(
            saved.page_content == doc.page_content and saved.metadata == doc.metadata,
            f"Wrong text or metadata at {i}",
        )
    matrix = index.reconstruct_n(0, n)
    norms = np.linalg.norm(matrix, axis=1)
    require(np.isfinite(matrix).all() and np.max(np.abs(norms - 1)) < 1e-5, "Invalid unit vectors")
    return {
        "documents_checked": n,
        "dimension": index.d,
        "min_norm": float(norms.min()),
        "max_norm": float(norms.max()),
        "matrix_bytes": matrix.nbytes,
    }


def _reload(folder, embeddings, digest):
    # Only for the project's own trusted save_local output. Hashes detect accidental changes,
    # not a malicious replacement of both the manifest and the files.
    manifest = read_json(folder / "manifest.json")
    require(manifest["input_sha256"] == digest and manifest["model"] == MODEL, "Stale snapshot")
    for name in FILES:
        require(checksum(folder / name) == manifest["files"][name]["sha256"], "Changed file: " + name)
    return FAISS.load_local(
        str(folder), embeddings, distance_strategy=STRATEGY, allow_dangerous_deserialization=True
    )


def load_store(provider="cpu"):
    """Load our trusted local snapshot, rejecting stale input or changed files."""
    return _reload(OUTPUT, BGEEmbeddings(provider), checksum(CHUNKS))


def build(provider, batch_size=32):
    docs, digest = read_inputs()
    embeddings = BGEEmbeddings(provider, batch_size)
    print(f"Building {len(docs)} chunks with {embeddings.root}", flush=True)
    start = time.monotonic()
    store = create_store(docs, embeddings)
    elapsed = round(time.monotonic() - start, 2)
    lengths = [doc.metadata["token_count"] for doc in docs]
    require(lengths == embeddings.lengths, "Token counts changed")
    result = validate(store, docs)
    with tempfile.TemporaryDirectory(dir=DATA, prefix=".faiss-") as tmp:
        stage = Path(tmp)
        store.save_local(str(stage))
        manifest = {
            "created_utc": datetime.now(UTC).isoformat(),
            "input": "data/chunks/indexable.jsonl",
            "input_sha256": digest,
            "chunks": len(docs),
            "tokens": sum(lengths),
            "max_tokens": max(lengths),
            "languages": dict(Counter(doc.metadata["language"] for doc in docs)),
            "collections": dict(Counter(doc.metadata["collection"] for doc in docs)),
            "model": MODEL,
            "model_path": str(embeddings.root),
            "provider": embeddings.session.get_providers()[0],
            "batch_size_limit": batch_size,
            "runtime": {
                "onnxruntime": ort.__version__,
                **{
                    name: version(name)
                    for name in [
                        "langchain-core",
                        "langchain-community",
                        "faiss-cpu",
                        "tokenizers",
                        "numpy",
                    ]
                },
            },
            "index": "IndexFlatIP",
            "score": "cosine",
            "build_seconds": elapsed,
            "validation": result,
            "files": {
                name: {"sha256": checksum(stage / name), "bytes": (stage / name).stat().st_size}
                for name in FILES
            },
        }
        (stage / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )
        reloaded = _reload(stage, embeddings, digest)
        require(validate(reloaded, docs) == result, "Reload failed")
        require(checksum(CHUNKS) == digest, "Chunks changed while building")
        OUTPUT.mkdir(parents=True, exist_ok=True)
        for name in (*FILES, "manifest.json"):
            os.replace(stage / name, OUTPUT / name)
    print(result, f"build_seconds={elapsed}", flush=True)
