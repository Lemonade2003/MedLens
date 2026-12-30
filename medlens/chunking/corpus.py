"""One checked, ordered corpus for all retrieval backends."""

from langchain_core.documents import Document

from medlens.loading.base import DATA, checksum, jsonl, read_json, require, sha

from .text import DIGEST

CHUNKS = DATA / "chunks/indexable.jsonl"


def read_inputs(path=CHUNKS):
    upstream = read_json(path.with_name("summary.json"))
    digest = checksum(path)
    require(upstream["output_sha256"][path.name] == digest, "Run chunk-check before building")
    require(upstream["tokenizer_sha256"] == DIGEST, "Tokenizer mismatch")
    docs = [Document(**item) for item in jsonl(path)]
    require(len(docs) == upstream["candidate_audit"]["eligible"] > 0, "Unexpected chunk count")
    seen, texts = set(), set()
    for doc in docs:
        require(doc.id and doc.id not in seen, "Invalid chunk ID")
        text_hash = sha(doc.page_content.encode())
        require(doc.page_content.strip() and text_hash == doc.metadata["text_sha256"], doc.id)
        require(text_hash not in texts and not doc.metadata.get("needs_source_context"), doc.id)
        seen.add(doc.id)
        texts.add(text_hash)
    return docs, digest
