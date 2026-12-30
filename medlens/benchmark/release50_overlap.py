"""Question overlap audit for a fixed release. No question is changed using a similarity score."""

import numpy as np

from medlens.loading.base import jsonl, require
from medlens.vectorstore.embeddings import BGEEmbeddings

from .files import write
from .rank_eval import csv_text
from .rank_run import checked
from .release50_run import ROOT, questions


def main():
    dev = list(jsonl(checked("beir/queries.jsonl")))
    test = questions()
    together = dev + test
    query = [t["text"] for t in together]
    require(len(set(query)) == len(query) == 50, "Repeated question text")
    embeddings = BGEEmbeddings(provider="cpu")
    matrix = np.asarray(embeddings.embed_documents(query))
    unit = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
    similarity = unit @ unit.T
    np.fill_diagonal(similarity, -np.inf)
    hits = []
    for i, current in enumerate(test, len(dev)):
        for tag, begin, end in (("dev", 0, len(dev)), ("test", len(dev), len(query))):
            j = begin + int(similarity[i, begin:end].argmax())
            cosine = float(similarity[i, j])
            hits.append(
                {
                    "id": current["_id"],
                    "question": current["text"],
                    "split": tag,
                    "neighbour": together[j]["_id"],
                    "other": query[j],
                    "cosine": cosine,
                    "review": int(cosine >= 0.92),
                }
            )
    out = ROOT / "similarity.csv"
    if not out.exists():
        require(not (ROOT / "manifest.json").exists(), "Frozen release")
        write(out, csv_text(hits))
    else:
        require(out.read_bytes() == csv_text(hits).encode(), "Similarity drift")
    for tag in ("dev", "test"):
        group = [r for r in hits if r["split"] == tag]
        print(tag, sum(r["review"] for r in group), max(group, key=lambda r: r["cosine"]))


if __name__ == "__main__":
    main()
