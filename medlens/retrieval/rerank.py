"""Local BGE cross-encoder. A batch is a list of separate (raw question, chunk) pairs."""

import hashlib
import math
import os
from functools import cached_property
from pathlib import Path
from typing import Protocol

import numpy as np
import onnxruntime as ort
from langchain_core.documents import Document
from tokenizers import Tokenizer

from medlens.loading.base import ROOT, require

MODEL = "onnx-community/bge-reranker-v2-m3-ONNX"
REVISION = "6f5ff65298512715a1e669753bc754d2bc8f367b"
WEIGHTS = "onnx/model_int8.onnx"
HASHES = {
    "tokenizer.json": "8bf8afbfd11306bd872018c53bfdf2e160a56f8edbcf49933324404791c148d3",
    WEIGHTS: "912fc1215c2dbff6499700534bd8d31253af01573861abbfc43afd1fab6cce5d",
}
PAIR_LIMIT = 1024  # Application guard, including pair separators. Do not truncate source text.
MODEL_DIR = "models/bge-reranker-v2-m3"


class Scorer(Protocol):
    def score(self, question: str, passages: list[str]) -> list[float]: ...


class BGEReranker:
    """One lazy tokenizer and ONNX session per instance, reusable across calls."""

    def __init__(self, root: Path | None = None):
        local = ROOT / MODEL_DIR
        archive = ROOT.parent / "archive/MedLens-v3/snapshot" / MODEL_DIR
        default = local if (local / WEIGHTS).is_file() else archive
        self.root = Path(root or os.environ.get("MEDLENS_RERANK_DIR") or default).resolve()

    def _checked(self, name):
        path = self.root / name
        require(path.is_file(), f"Missing {path}. Set MEDLENS_RERANK_DIR or use query-rrf.")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        require(digest == HASHES[name], f"Unexpected reranker file: {name}")
        return str(path)

    @cached_property
    def encoder(self):
        tokenizer = Tokenizer.from_file(self._checked("tokenizer.json"))
        tokenizer.no_padding()
        tokenizer.no_truncation()
        return tokenizer

    @cached_property
    def session(self):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 6
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        return ort.InferenceSession(
            self._checked(WEIGHTS), sess_options=opts, providers=["CPUExecutionProvider"]
        )

    def _batch(self, rows):
        pad = self.encoder.token_to_id("<pad>")
        require(pad is not None, "Missing reranker padding token")
        ids = np.full((len(rows), max(map(len, rows))), pad, dtype=np.int64)
        mask = np.zeros_like(ids)
        for i, row in enumerate(rows):
            ids[i, : len(row)] = row
            mask[i, : len(row)] = 1
        (logits,) = self.session.run(["logits"], {"input_ids": ids, "attention_mask": mask})
        require(logits.shape == (len(rows), 1), "Expected one reranker logit per pair")
        return logits[:, 0]

    def score(self, question: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        require(question.strip() and all(p.strip() for p in passages), "Empty query or passage")
        pairs = self.encoder.encode_batch([(question, passage) for passage in passages])
        rows = [pair.ids for pair in pairs]
        require(max(map(len, rows)) <= PAIR_LIMIT, f"Query + chunk exceeds {PAIR_LIMIT} tokens")
        # Group similar lengths to avoid excess padding. Undo this order before returning logits.
        order = sorted(range(len(rows)), key=lambda i: len(rows[i]), reverse=True)
        scores = np.empty(len(rows), dtype=np.float32)
        pos = 0
        while pos < len(order):
            size = min(8, max(1, 2048 // len(rows[order[pos]])))
            batch = order[pos : pos + size]
            scores[batch] = self._batch([rows[i] for i in batch])
            pos += len(batch)
        return scores.tolist()


def rerank(
    question: str, candidates: list[Document], *, k: int = 5, scorer: Scorer | None = None
) -> list[Document]:
    """Rank all RRF finalists by raw logit. Ties retain their original RRF order."""
    require(type(k) is int and k > 0, "k must be a positive integer")
    require(question.strip(), "Empty question")
    if not candidates:
        return []
    if scorer is None:
        scorer = BGEReranker()
    scores = scorer.score(question, [doc.page_content for doc in candidates])
    require(len(scores) == len(candidates), "Reranker score count mismatch")
    require(all(math.isfinite(x) for x in scores), "Non-finite reranker score")
    order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    hits = []
    for rank, i in enumerate(order[:k], 1):
        doc = candidates[i]
        info = {"rank": rank, "score": float(scores[i])}
        hit = doc.model_copy(deep=True)
        hit.metadata["rerank"] = info
        hits.append(hit)
    return hits
