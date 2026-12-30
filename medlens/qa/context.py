"""Select complete chunks, then bind every displayed quotation to that exact set."""

import re

from medlens.loading.base import encode, require

from .links import source_links

TOP_K = 5
MAX_CHARS = 14_000
FIELDS = ("ref", "source", "collection", "title", "locator", "text")


def build_context(question, hits, *, top_k=TOP_K, max_chars=MAX_CHARS):
    """Preserve supplied order (rerank or MMR). Budget includes JSON framing and question."""
    require(isinstance(question, str) and question.strip() and top_k > 0, "Invalid question or k")
    evidence, sources, ranking = [], [], []
    packet = {"question": question, "evidence": evidence}
    prompt = encode(packet)
    require(len(prompt) <= max_chars, "Question exceeds context budget")
    ids, texts = set(), set()
    stopped = False
    for doc in hits:
        m = doc.metadata
        require(doc.id and doc.page_content.strip(), "Missing chunk ID or text")
        links = source_links(m)
        row = {
            "id": doc.id,
            "title": links["title"],
            "source": links["source"],
            "rank": m["rerank"]["rank"],
            "score": float(m["rerank"]["score"]),
            "rrf_rank": m["rrf"]["rank"],
            "ranks": m["rrf"]["ranks"],
            "ref": "",
        }
        if "mmr" in m:
            row["mmr"] = m["mmr"]
        ranking.append(row)
        if stopped or len(sources) >= top_k or doc.id in ids or doc.page_content in texts:
            continue
        source = {**row, **links, "ref": f"S{len(sources) + 1}", "text": doc.page_content}
        evidence.append({k: source[k] for k in FIELDS})
        proposal = encode(packet)
        if len(proposal) > max_chars:
            evidence.pop()
            stopped = True
            continue
        prompt = proposal
        row["ref"] = source["ref"]
        sources.append(source)
        ids.add(doc.id)
        texts.add(doc.page_content)
    return {"sources": sources, "ranking": ranking, "prompt": prompt, "context_chars": len(prompt)}


def _fields(obj, keys):
    require(isinstance(obj, dict) and obj.keys() == set(keys), "Invalid answer fields")


def _plain(s):
    return isinstance(s, str) and not re.search(
        r"(?i)(?:(?<![a-z0-9])S\d+(?![a-z0-9])|https?://|\[\d+\])", s
    )


def validate_answer(raw, sources):
    """Mechanical alignment only. A literal match does not imply factual support."""
    _fields(raw, ("status", "claims", "gap"))
    state, claims, gap = raw["status"], raw["claims"], raw["gap"]
    require(isinstance(claims, list) and _plain(gap), "Invalid response")
    require(
        state == "answered"
        and claims
        and gap == ""
        or state == "partial"
        and claims
        and gap.strip()
        or state == "insufficient"
        and not claims
        and gap.strip(),
        "Inconsistent answer state",
    )
    bodies = {s["ref"]: s["text"] for s in sources}
    for claim in claims:
        _fields(claim, ("text", "citations"))
        text, citations = claim["text"], claim["citations"]
        require(_plain(text) and text.strip(), "Invalid claim")
        require(
            not re.search(
                r"(?:资料|材料|原文|证据|片段|文献|上下文)[中里并均都]{0,3}(?:未|没有|无法|不足|缺乏)",
                text,
            ),
            "Evidence gaps belong in gap",
        )
        require(isinstance(citations, list) and citations, "Missing citations")
        for citation in citations:
            _fields(citation, ("ref", "quote"))
            key, quote = citation["ref"], citation["quote"]
            require(isinstance(key, str) and key in bodies, "Unknown reference")
            require(isinstance(quote, str) and quote.strip() and quote in bodies[key], "Invalid quote")
    return raw
