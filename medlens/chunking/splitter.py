"""Split a loaded LangChain parent into traceable LangChain children."""

import itertools

from langchain_core.documents import Document

from medlens.cleaning.edits import to_source
from medlens.loading.base import require, sha

from .tables import pdf_fields, pdf_grid, web_page
from .text import LIMIT, OVERLAP, Budget, Part, join, prefix


class Chunker:
    def __init__(self, budget=None):
        self.budget = budget or Budget()

    def _parts(self, doc, head):
        m = doc.metadata
        body = doc.page_content
        if self.budget.fits(head, body):
            yield Part(0, len(body), "intact")
        elif m["kind"] == "grid":
            yield from pdf_grid(self.budget, body, head, m["table"])
        elif m["kind"] == "table_row":
            yield from pdf_fields(self.budget, body, head)
        elif m.get("tables"):
            yield from web_page(self.budget, body, head, m["tables"])
        else:
            yield from self.budget.prose(body, head)

    def split(self, doc: Document) -> list[Document]:
        m = doc.metadata
        body = doc.page_content
        head = prefix(m)
        require(doc.id and body.strip() and sha(body.encode()) == m["text_sha256"], doc.id)
        parts = list(self._parts(doc, head))
        require(parts, doc.id)
        # Assign separator whitespace to the preceding slice. Reassembling novel
        # characters must reproduce even the original newlines exactly.
        for prev, nxt in itertools.pairwise(parts):
            if prev.end < nxt.start and not body[prev.end : nxt.start].strip():
                prev.end = nxt.start
        if not body[parts[-1].end :].strip():
            parts[-1].end = len(body)
        if not body[: parts[0].start].strip():
            parts[0].start = 0
        result = []
        cursor = 0
        for i, part in enumerate(parts, 1):
            a, b = part.start, part.end
            raw = body[a:b]
            require(0 <= a < b <= len(body) and b > cursor and raw.strip(), (doc.id, a, b))
            require(a <= cursor, ("Coverage gap", doc.id, cursor, a))
            overlap = self.budget.size(body[a:cursor])
            require(overlap <= OVERLAP, (doc.id, overlap))
            header = head + ("\n" + part.context if part.context else "")
            text = join(header, raw)
            n = self.budget.count(text)
            require(n <= LIMIT, (doc.id, part.mode, n))
            key = f"{doc.id}#c{i:03d}"
            # Large parent-only structures stay in the loaded snapshot. Original offsets
            # are relative to the parent body, not to the prefixed text.
            meta = {
                k: v
                for k, v in m.items()
                if k not in {"tables", "ranges", "units", "values", "text_sha256"}
            }
            meta.update(part.info)
            if "source_spans" in m:
                meta["loaded_spans"] = to_source(meta.pop("source_spans"), a, b)
            meta.update(
                parent_id=doc.id,
                source_id=m["doc_id"],
                parent_text_sha256=m["text_sha256"],
                chunk_index=i,
                chunk_count=len(parts),
                chunk_strategy=part.mode,
                start_char=a,
                end_char=b,
                original_text=raw,
                context_header=header,
                text_sha256=sha(text.encode()),
                token_count=n,
                overlap_tokens=overlap,
                table_count=len(m.get("tables", [])),
            )
            if m.get("evidence_refs"):
                selected = []
                for ref in m["evidence_refs"]:
                    if ref["end"] <= a or ref["start"] >= b:
                        continue
                    require(a <= ref["start"] < ref["end"] <= b, ("Split curated field", doc.id))
                    selected.append(ref)
                meta["evidence_refs"] = selected
            result.append(Document(id=key, page_content=text, metadata=meta))
            cursor = b
        require(not body[cursor:].strip(), ("Missing tail", doc.id))
        return result
