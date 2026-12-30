"""Independent CSC/score checks and local, paired retrieval examples. No network calls."""

import json
import math
import os
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np

from medlens.loading.base import DATA, checksum, encode, read_json, require, sha

from .bm25 import OUTPUT, PARAMS, load_index
from .retriever import MedicalBM25Retriever


def verify_weights(index):
    """Recompute every posting from text, without using BM25S IDF, TF, DF or lengths."""
    counts = [Counter(index.tokenizer(d.page_content)) for d in index.docs]
    lengths = [c.total() for c in counts]
    require(lengths == index.lengths, "Tokenizer output changed")
    df = Counter()
    for frequencies in counts:
        df.update(frequencies.keys())
    n = len(counts)
    avg = sum(lengths) / n
    k1, b = PARAMS["k1"], PARAMS["b"]
    norm = [k1 * (1 - b + b * dl / avg) for dl in lengths]
    require(df.keys() == index.engine.vocab_dict.keys(), "Wrong indexed terms")
    require(df.total() == len(index.engine.scores["data"]), "Incorrect posting count")
    error = 0.0
    for term, freq in df.items():
        ids, values = index.postings(term)
        rows = ids.tolist()
        require(len(rows) == len(set(rows)) == freq, f"Wrong DF: {term}")
        idf = math.log1p((n - freq + 0.5) / (freq + 0.5))
        for i, weight in zip(rows, values.tolist(), strict=True):
            tf = counts[i][term]
            reference = idf * tf / (tf + norm[i])
            diff = abs(reference - weight)
            if not tf or diff > 2e-6:
                raise ValueError(f"Incorrect posting: {term} @ {i}")
            error = max(error, diff)
    return counts, {"postings_checked": df.total(), "max_abs_error": error}


def check():
    index = load_index()
    _, result = verify_weights(index)
    retriever = MedicalBM25Retriever(index=index)
    for query in ("", "的 和 吗", "medlensoovtmp467945"):
        require(not retriever.invoke(query), "Unexpected hit on empty/OOV input")
    print(encode(result))
    return result


def review_key(query, doc):
    # Bind judgements to the exact question and source text, independently of route or rank.
    return sha((query + "\n" + doc.id + "\n" + doc.page_content).encode())[:16]


def summarise(queries):
    summary = {"mean_overlap_at_10": sum(q["overlap"] for q in queries) / len(queries)}
    for route in ("bm25", "faiss"):
        lists = [q[route][:3] for q in queries]
        grades = [[h["review"]["grade"] if h["review"] else None for h in hits] for hits in lists]
        complete = [g for g in grades if len(g) == 3 and None not in g]
        summary[route] = {
            "fully_reviewed_queries": len(complete),
            "direct_at_1": sum(g[0] == 2 for g in complete),
            "any_direct_in_3": sum(2 in g for g in complete),
            "direct_slots": sum(g.count(2) for g in complete),
            "reviewed_slots": 3 * len(complete),
        }
    return summary


def paired_results(index, dense, reviews):
    retriever = MedicalBM25Retriever(index=index, k=10)
    queries, used = [], set()
    for demo in dense:
        text = demo["text"]
        tokens = index.tokenizer(text)
        sparse = [doc.metadata["bm25"] for doc in retriever.invoke(text)]
        faiss = [{"row": i, "score": score} for i, score in demo["hits"]]
        for hit in sparse:
            require(abs(sum(hit["terms"].values()) - hit["score"]) < 1e-5, "Term breakdown mismatch")
        for results in (sparse, faiss):
            for rank, hit in enumerate(results, 1):
                doc = index.docs[hit["row"]]
                key = review_key(text, doc)
                review = reviews.get(key) if rank <= 3 else None
                if review is not None:
                    require(review["grade"] in (0, 1, 2) and review["note"].strip(), "Invalid review")
                    used.add(key)
                hit.update(id=doc.id, rank=rank, review=review)
        overlap = len({x["id"] for x in sparse} & {x["id"] for x in faiss})
        queries.append(
            {"text": text, "tokens": tokens, "bm25": sparse, "faiss": faiss, "overlap": overlap}
        )
    return queries, len(used)


def _timings(index, queries):
    """Latency for an already-loaded LangChain retriever, including tokenization and explanation."""
    retriever = MedicalBM25Retriever(index=index, k=10)
    samples = []
    for _ in range(10):
        for q in queries:
            start = time.perf_counter()
            hits = retriever.invoke(q["text"])
            samples.append((time.perf_counter() - start) * 1000)
            require([h.id for h in hits] == [h["id"] for h in q["bm25"]], "Unstable BM25 results")
    return {
        "runs": len(samples),
        "median_ms": float(np.median(samples)),
        "p95_ms": float(np.percentile(samples, 95)),
    }


def _page_data(index, counts, queries):
    rows = []
    for i, doc in enumerate(index.docs):
        m = doc.metadata
        rows.append(
            {
                "id": doc.id,
                "parent": m["parent_id"],
                "part": m["chunk_index"],
                "title": m["title"],
                "heading": m["heading"],
                "source": m["collection"],
                "loc": m["locator"],
                "lang": m["language"],
                "text": doc.page_content,
                "dl": index.lengths[i],
            }
        )
    terms = {}
    keys = ["间接胆红素", "直接胆红素", "升高", "偏高", "标本", "ca19-9", "ldl-c", "正常", "hba1c"]
    keys.extend(t for q in queries for t in q["tokens"])
    examples = list(dict.fromkeys(keys))
    for term in dict.fromkeys([*examples, *index.engine.vocab_dict]):
        ids, weights = index.postings(term)
        df = len(ids)
        terms[term] = {
            "column": index.engine.vocab_dict.get(term),
            "offset": int(index.engine.scores["indptr"][index.engine.vocab_dict[term]]) if df else None,
            "df": df,
            "idf": math.log1p((len(counts) - df + 0.5) / (df + 0.5)) if df else 0,
            "postings": sorted(
                [[int(i), counts[i][term], float(w)] for i, w in zip(ids, weights, strict=True)]
            ),
        }
    return {
        "stats": index.manifest["stats"],
        "rows": rows,
        "terms": terms,
        "queries": queries,
        "examples": examples,
    }


def render():
    # The dense branch is only needed for this comparison, never for BM25 queries.
    from medlens.vectorstore.viewer import check_store, examples

    index = load_index()
    counts, validation = verify_weights(index)
    store, docs, matrix, manifest, _ = check_store()
    require(manifest["input_sha256"] == index.manifest["input_sha256"], "Different corpus snapshots")
    require([d.id for d in docs] == [d.id for d in index.docs], "FAISS row IDs differ")
    dense, _ = examples(store, docs, matrix)
    review_file = Path(__file__).with_name("demo_review.json")
    queries, reviewed = paired_results(index, dense, read_json(review_file))
    summary = summarise(queries)
    summary["unique_reviews"] = reviewed
    summary["warm_bm25"] = _timings(index, queries)
    report = {
        "input_sha256": manifest["input_sha256"],
        "bm25_manifest_sha256": checksum(OUTPUT / "manifest.json"),
        "faiss_files": manifest["files"],
        "reviews_sha256": checksum(review_file),
        "review_method": "Independent AI, blinded union of top 3 per query, 2=direct, 1=partial, 0=unsupported. Unrated=null.",
        "validation": validation,
        "summary": summary,
        "queries": queries,
    }
    data = _page_data(index, counts, queries)
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    require(template.count("__BM25_DATA__") == 1, "Bad viewer template")
    page = template.replace(
        "__BM25_DATA__",
        json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
            "<", r"\u003c"
        ),
    )
    with tempfile.TemporaryDirectory(dir=DATA, prefix=".bm25-view-") as tmp:
        stage = Path(tmp)
        (stage / "comparison.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
        (stage / "index.html").write_text(page, encoding="utf8")
        for name in ("comparison.json", "index.html"):
            os.replace(stage / name, OUTPUT / name)
    print(encode(validation), encode(summary), flush=True)
    return report
