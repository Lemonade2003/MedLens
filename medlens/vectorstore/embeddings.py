"""BGE-M3 ONNX backend for LangChain. The archived model already provides sentence pooling."""

import hashlib
import os
import time
from functools import cached_property
from pathlib import Path

import numpy as np
import onnxruntime as ort
from langchain_core.embeddings import Embeddings

from medlens.chunking.text import DIGEST, LIMIT, Budget
from medlens.loading.base import ROOT, require

DIM = 1024
ARCHIVE = ROOT.parent / "archive/MedLens-v3/snapshot/models/bge-m3"
LOCAL = ROOT / "models/bge-m3"
HASHES = {
    "tokenizer.json": DIGEST,
    "onnx/model.onnx": "f84251230831afb359ab26d9fd37d5936d4d9bb5d1d5410e66442f630f24435b",
    "onnx/model.onnx_data": "1eebfb28493f67bba03ce0ef64bfdc7fc5a3bd9d7493f818bb1d78cd798416b4",
}
MODEL = {
    "name": "BAAI/bge-m3",
    "revision": "5617a9f61b028005a4858fdac845db406aefb181",
    "sha256": HASHES,
    "output": "sentence_embedding",
    "dimension": DIM,
    "normalization": "L2",
    "dtype": "float32",
    "token_budget": LIMIT,
}


def model_path():
    if os.environ.get("MEDLENS_BGE_DIR"):
        return Path(os.environ["MEDLENS_BGE_DIR"]).resolve()
    return LOCAL if (LOCAL / "onnx/model.onnx").exists() else ARCHIVE


def unit_rows(values):
    matrix = np.ascontiguousarray(values, dtype=np.float32)
    require(matrix.ndim == 2 and matrix.shape[1] == DIM, "Unexpected BGE-M3 shape")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    require(np.isfinite(norms).all() and np.all(norms > 1e-9), "Non-finite or zero embedding")
    return matrix / norms


class BGEEmbeddings(Embeddings):
    """Embed page_content and queries in the same space, with no silent truncation."""

    def __init__(self, provider="cpu", batch_size=32):
        require(provider in {"cpu", "directml"} and batch_size > 0, "Invalid provider or batch size")
        self.provider = provider
        self.batch_size = batch_size
        self.root = model_path()
        self.encoder = Budget(self.root / "tokenizer.json").encoder
        self.pad = self.encoder.token_to_id("<pad>")
        require(self.pad is not None, "Missing pad token")
        self.lengths = []

    @cached_property
    def session(self):
        for name in ("onnx/model.onnx", "onnx/model.onnx_data"):
            with (self.root / name).open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            require(digest == HASHES[name], f"Wrong BGE-M3 file: {name}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2 if self.provider == "directml" else 6
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.enable_mem_pattern = False
        opts.enable_cpu_mem_arena = False
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        providers = ["CPUExecutionProvider"]
        if self.provider == "directml":
            require("DmlExecutionProvider" in ort.get_available_providers(), "Use --provider cpu")
            providers.insert(0, "DmlExecutionProvider")
        session = ort.InferenceSession(
            str(self.root / "onnx/model.onnx"), sess_options=opts, providers=providers
        )
        require(session.get_providers()[0] == providers[0], "Failed to start " + providers[0])
        require(MODEL["output"] in {v.name for v in session.get_outputs()}, "Missing sentence output")
        return session

    def _batch(self, rows):
        ids = np.full((len(rows), max(map(len, rows))), self.pad, dtype=np.int64)
        mask = np.zeros_like(ids)
        for i, row in enumerate(rows):
            ids[i, : len(row)] = row
            mask[i, : len(row)] = 1
        (vectors,) = self.session.run([MODEL["output"]], {"input_ids": ids, "attention_mask": mask})
        require(len(vectors) == len(rows), "Lost embedding rows")
        return unit_rows(vectors)

    def _encode(self, texts):
        require(all(t.strip() for t in texts), "Empty embedding input")
        tokens = [e.ids for e in self.encoder.encode_batch(texts)]
        lengths = list(map(len, tokens))
        require(max(lengths) <= LIMIT, f"Input exceeds {LIMIT} tokens. Rechunk instead of truncating.")
        # Sort to reduce padding, then scatter back by the original JSONL positions.
        order = sorted(range(len(texts)), key=lengths.__getitem__, reverse=True)
        vectors = np.empty((len(order), DIM), dtype=np.float32)
        start = time.monotonic()
        pos = 0
        while pos < len(order):
            count = min(self.batch_size, 4096 // lengths[order[pos]])
            batch = order[pos : pos + count]
            vectors[batch] = self._batch([tokens[i] for i in batch])
            pos += len(batch)
            if len(order) > 100 and (
                pos == len(batch) or pos // 250 > (pos - len(batch)) // 250 or pos == len(order)
            ):
                print(
                    f"{self.provider} {pos}/{len(order)} · {time.monotonic() - start:.1f}s", flush=True
                )
        return vectors, lengths

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        matrix, self.lengths = self._encode(texts)
        return matrix.tolist()

    def embed_query(self, text: str) -> list[float]:
        matrix, _ = self._encode([text])
        return matrix[0].tolist()
