"""Read-back checks, real retrieval examples, and a self-contained offline learning page."""

import os
from pathlib import Path
from uuid import uuid4

import numpy as np

from medlens.loading.base import NAMES, encode, read_json, require

from .store import OUTPUT, load_store, read_inputs, validate

QUERIES = (
    "白蛋白偏低可能与哪些因素有关？",
    "CEA 检测有什么用途？",
    "糖化血红蛋白 HbA1c 反映什么？",
    "白细胞计数升高有哪些常见原因？",
    "测白蛋白需要哪种标本？",
    "甲状腺功能检查中的 TSH 是什么？",
    "What is an ALT blood test used for?",
    "Which tests measure kidney function?",
)


def check_store():
    docs, digest = read_inputs()
    store = load_store()
    manifest = read_json(OUTPUT / "manifest.json")
    verified = validate(store, docs)
    require(
        verified == manifest["validation"] and digest == manifest["input_sha256"], "Manifest mismatch"
    )
    matrix = store.index.reconstruct_n(0, len(docs))
    # Fresh CPU inference is independent of the DirectML batches used for the build.
    samples = {}
    for i, doc in enumerate(docs):
        samples.setdefault(doc.metadata["collection"], i)
    similarities = []
    for i in samples.values():
        query = store.embedding_function.embed_query(docs[i].page_content)
        similarities.append(float(np.dot(matrix[i], query)))
    require(min(similarities) > 0.999, "Re-encoded text differs from its indexed vector")
    print(
        f"Verified {len(docs)} documents, {len(samples)} source probes, min cosine={min(similarities):.8f}"
    )
    return store, docs, matrix, manifest, similarities


def examples(store, docs, matrix):
    numbers = {doc.id: i for i, doc in enumerate(docs)}
    demos, vectors = [], {}
    for query in QUERIES:
        q = store.embedding_function.embed_query(query)
        results = store.similarity_search_with_score_by_vector(q, k=10)
        full = matrix @ np.asarray(q, dtype=np.float32)
        hits = []
        for doc, score in results:
            i = numbers[doc.id]
            require(abs(float(score) - full[i]) < 2e-6, f"Dot product mismatch for {doc.id}")
            vectors[i] = matrix[i].tolist()
            hits.append([i, float(score)])
        scores = [score for _, score in hits]
        require(np.allclose(scores, np.sort(full)[::-1][:10], atol=2e-6, rtol=0), "Top 10 mismatch")
        demos.append({"text": query, "vec": q, "hits": hits})
        print(f"{query} -> {results[0][0].id} ({scores[0]:.5f})")
    return demos, vectors


def render(store, docs, matrix, manifest, similarities):
    demos, vectors = examples(store, docs, matrix)
    rows = []
    for i, doc in enumerate(docs):
        m = doc.metadata
        rows.append(
            {
                "id": doc.id,
                "parent": m["parent_id"],
                "part": m["chunk_index"],
                "source": m["collection"],
                "lang": m["language"],
                "title": m["title"],
                "heading": m["heading"],
                "loc": m["locator"],
                "n": m["token_count"],
                "flags": m["review_flags"],
                "alias": m["equivalent_chunk_ids"],
                "text": doc.page_content,
                "prefix": m["context_header"],
                "sample": matrix[i, :12].tolist(),
                "norm": float(np.linalg.norm(matrix[i])),
            }
        )
    data = {
        "manifest": manifest,
        "demos": demos,
        "vectors": vectors,
        "rows": rows,
        "sources": NAMES,
        "probes": similarities,
    }
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    page = template.replace("__VECTOR_DATA__", encode(data).replace("<", r"\u003c"))
    tmp = OUTPUT / f".{uuid4().hex}.tmp"
    try:
        tmp.write_text(page, encoding="utf8")
        os.replace(tmp, OUTPUT / "index.html")
    finally:
        tmp.unlink(missing_ok=True)
    print(OUTPUT / "index.html")
