"""Auditable LangChain transform, preserving all original files and exact offsets."""

from langchain_core.documents import BaseDocumentTransformer, Document

from medlens.loading.base import require, sha

from .edits import Edits
from .manuals import footer_positions, manual
from .web import website


class KnowledgeCleaner(BaseDocumentTransformer):
    def transform_documents(self, documents, **kwargs):
        docs = list(documents)
        self.audit = []
        self.positions = footer_positions(docs)
        selected = []
        for doc in docs:
            e = Edits(doc)
            m = e.m
            require(sha(e.text.encode()) == m["text_sha256"], doc.id)
            if m["collection"] == "china_pdf":
                manual(e, self.positions)
            elif m["collection"] in ("medlineplus", "international_web", "china_web"):
                website(e)
            after, spans = e.slice()
            if not after and not e.decision:
                e.mark("empty_after_cleaning")
            action = e.decision or ("keep" if e.text == after else "cleaned")
            publish = action in ("keep", "cleaned")
            self.audit.append(
                {
                    "id": doc.id,
                    "collection": m["collection"],
                    "kind": m["kind"],
                    "role": e.role,
                    "locator": m["locator"],
                    "title": m["title"],
                    "status": action,
                    "reasons": dict(e.reasons),
                    "before": len(e.text),
                    "after": len(after) if publish else 0,
                    "source_spans": spans if publish else [],
                    "loaded_sha256": m["text_sha256"],
                }
            )
            if not publish:
                continue
            m.update(
                cleaning_status=action,
                content_type=e.role,
                cleaning_reasons=sorted(e.reasons),
                source_spans=spans,
                loaded_sha256=m["text_sha256"],
                text_sha256=sha(after.encode()),
            )
            selected.append(Document(id=doc.id, page_content=after, metadata=m))
        return selected
