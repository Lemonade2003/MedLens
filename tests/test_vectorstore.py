"""Small deterministic tests of the production embedding and storage contracts."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from medlens.loading.base import checksum, encode
from medlens.vectorstore.embeddings import DIM, LIMIT, MODEL, BGEEmbeddings, unit_rows
from medlens.vectorstore.store import FILES, _reload, create_store, validate


class SmallEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        v = np.zeros(DIM, dtype=np.float32)
        v[0 if text == "ALB" else 1] = 1
        return v.tolist()


class EmbeddingTests(unittest.TestCase):
    def test_norm_validation(self):
        v = np.zeros((1, DIM))
        for bad in [v, np.full_like(v, np.nan), v[:, :2]]:
            with self.assertRaises(ValueError):
                unit_rows(bad)
        v[0, :2] = (3, 4)
        np.testing.assert_allclose(unit_rows(v)[0, :2], [0.6, 0.8])

    def test_sort_and_scatter_and_budget(self):
        # No weights required. Token count itself is a deterministic marker for each row.
        model = BGEEmbeddings.__new__(BGEEmbeddings)
        model.batch_size = 2
        model.encoder = Mock()
        model.encoder.encode_batch.side_effect = lambda texts: [
            SimpleNamespace(ids=[1] * len(t)) for t in texts
        ]
        model._batch = lambda rows: np.array([np.full(DIM, len(row)) for row in rows])
        vectors = model.embed_documents(["ab", "x" * LIMIT, "abc"])
        self.assertEqual([v[0] for v in vectors], [2, LIMIT, 3])
        self.assertEqual(model.embed_query("abc"), vectors[-1])
        self.assertEqual(model.embed_documents([]), [])
        for text in ("  ", "x" * (LIMIT + 1)):
            with self.assertRaises(ValueError):
                model.embed_query(text)

    def test_padding_mask(self):
        model = BGEEmbeddings.__new__(BGEEmbeddings)
        model.pad = 9
        model.session = Mock()
        model.session.run.return_value = [np.ones((2, DIM), dtype=np.float32)]
        model._batch([[4, 2], [4, 5, 2]])
        output, feed = model.session.run.call_args.args
        self.assertEqual(output, ["sentence_embedding"])
        self.assertEqual(feed["input_ids"].tolist(), [[4, 2, 9], [4, 5, 2]])
        self.assertEqual(feed["attention_mask"].tolist(), [[1, 1, 0], [1, 1, 1]])


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.encoder = SmallEmbeddings()
        self.docs = [
            Document(id="alpha#c001", page_content="ALB", metadata={"page": 1, "origin": ["a"]}),
            Document(id="beta#c001", page_content="ALT", metadata={"page": 2}),
        ]
        self.store = create_store(self.docs, self.encoder)

    def test_ids_scores_and_reopen(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            self.store.save_local(tmp)
            stats = {
                "input_sha256": "demo",
                "model": MODEL,
                "files": {name: {"sha256": checksum(path / name)} for name in FILES},
            }
            (path / "manifest.json").write_text(encode(stats), encoding="utf8")
            loaded = _reload(path, self.encoder, "demo")
            self.assertEqual(validate(loaded, self.docs)["documents_checked"], 2)
            results = loaded.similarity_search_with_score("ALT", k=2)
            self.assertEqual([r[0].id for r in results], ["beta#c001", "alpha#c001"])
            self.assertEqual([float(r[1]) for r in results], [1.0, 0.0])
            with patch("medlens.vectorstore.store.FAISS.load_local") as load:
                with self.assertRaisesRegex(ValueError, "Stale"):
                    _reload(path, self.encoder, "changed-input")
                (path / "index.pkl").write_bytes(b"broken")
                with self.assertRaisesRegex(ValueError, "Changed file"):
                    _reload(path, self.encoder, "demo")
                load.assert_not_called()

    def test_mapping_mismatch(self):
        self.store.index_to_docstore_id[0] = "beta#c001"
        with self.assertRaisesRegex(ValueError, "Wrong ID"):
            validate(self.store, self.docs)
