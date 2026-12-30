"""Offline, independent candidate lists for supplementary relevance review."""

import re
import unicodedata
from collections import defaultdict
from functools import lru_cache

from langchain_core.documents import Document


@lru_cache(maxsize=32768)
def _normalize(text: str) -> str:
    # Broken lines and full-width characters are common in the Chinese PDF rows.
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"(?<=[a-z0-9])[-‐‑‒–—](?=[a-z0-9])", " ", text)
    text = re.sub(r"(?<=[\u3400-\u9fff])\s+|\s+(?=[\u3400-\u9fff])", "", text)
    return " ".join(text.split())


def _patterns(names):
    patterns = {}
    for name in names:
        term = _normalize(name)
        if not any(c.isalnum() for c in term):
            continue
        left = r"(?<![a-z0-9])" if re.match("[a-z0-9]", term[0]) else ""
        right = r"(?![a-z0-9])" if re.match("[a-z0-9]", term[-1]) else ""
        patterns[term] = re.compile(left + re.escape(term) + right)
    return patterns


def _hits(patterns, text):
    # A literal precheck avoids running boundary regexes on most of the corpus.
    return {m.start() for term, rx in patterns.items() if term in text for m in rx.finditer(text)}


def _texts(doc):
    meta = doc.metadata
    header = meta.get("context_header") or "\n".join(
        filter(None, (meta.get("title"), meta.get("heading")))
    )
    raw = meta.get("original_text")
    if raw is None:
        raw = doc.page_content.removeprefix(header)
    return _normalize(header), _normalize(raw)


def _positions(meta):
    """Yield physical coordinates, never inferring document order from search ranks."""
    source = meta.get("source_id") or meta.get("doc_id")
    if not source:
        return
    scope = (meta.get("organization"), meta.get("source"), source, meta.get("doc_id"))
    if meta.get("parent_id") and meta.get("chunk_index"):
        yield (*scope, meta["parent_id"], "chunk"), meta["chunk_index"], meta["chunk_index"]
    if meta.get("table_id"):
        if meta.get("row"):
            yield (*scope, meta["table_id"], "row"), meta["row"], meta["row"]
    elif meta.get("table_number") and meta.get("row_start"):
        table = (*scope, meta.get("section"), meta["table_number"], "row")
        yield table, meta["row_start"], meta.get("row_end") or meta["row_start"]
    elif meta.get("section"):
        yield (*scope, "section"), meta["section"], meta["section"]
    elif meta.get("page"):
        yield (*scope, "page"), meta["page"], meta["page"]


def _rank(scores, docs):
    """Limit domination by long articles while retaining strong later sections."""
    counts = defaultdict(int)
    weighted = []
    for key in sorted(scores, key=lambda k: (-scores[k], k)):
        meta = docs[key].metadata
        article = meta.get("doc_id") or meta.get("source_id") or key
        weighted.append((2 * counts[article] - scores[key], key))
        counts[article] += 1
    return [key for _, key in sorted(weighted)]


def expand(terms: dict, filters: dict, docs: dict[str, Document], known: set[str]) -> dict[str, dict]:
    """Search the filtered corpus using only the supplied terms and document layout.

    Ranks are 1-based within each new-candidate list. Existing pool members can
    still establish physical context, exactly like any other matching chunk.
    """
    english = _patterns(terms.get("en", []))
    entities = {**english, **_patterns(terms.get("zh", []))}
    intents = _patterns(terms.get("intent", []))
    if not entities:
        return {}

    scores = {"english": {}, "body": {}, "neighbor": {}}
    locations = defaultdict(list)
    anchors = {}
    for key, doc in docs.items():
        meta = doc.metadata
        if not all(meta.get(field) == value for field, value in filters.items()):
            continue

        header, body = _texts(doc)
        heading_hits = _hits(entities, header)
        body_hits = _hits(entities, body)
        positions = list(_positions(meta))
        if key not in known:
            for group, first, last in positions:
                for edge in {first, last}:
                    locations[group, edge].append(key)
        if not heading_hits and not body_hits:
            continue

        intent_hits = _hits(intents, body)
        near = any(abs(i - j) <= 120 for i in intent_hits for j in body_hits)
        affinity = 3 * near + min(4, len(intent_hits)) + min(3, len(body_hits))
        # Anchor only direct matches, never recursively expand neighbors.
        for group, first, last in positions:
            strength = affinity + 2 * bool(heading_hits)
            for adjacent in (first - 1, last + 1):
                address = (group, adjacent)
                anchors[address] = max(anchors.get(address, 0), strength)

        if key in known:
            continue
        if meta.get("language", "en") == "en":
            en_header = _hits(english, header)
            en_body = _hits(english, body)
            if en_header or en_body:
                scores["english"][key] = affinity + 4 * bool(en_header) + 2 * bool(en_body)

        # Search the original text, not a repeated title. Favor mentions outside
        # the entity's own article. Allow strong literal hits without intent.
        if body_hits and (intent_hits or not intents or len(body_hits) >= 2 or heading_hits):
            scores["body"][key] = affinity + 2 * (not heading_hits) + 3 * bool(intent_hits)

    for address, strength in anchors.items():
        for key in locations.get(address, ()):
            meta = docs[key].metadata
            _, text = _texts(docs[key])
            intent = _hits(intents, text)
            entity = _hits(entities, text)
            # An adjacent table row often describes a different analyte.
            if address[0][-1] == "row" and not (intent or entity or meta.get("shared_from")):
                continue
            score = strength + 2 * bool(entity) + min(4, len(intent))
            scores["neighbor"][key] = max(scores["neighbor"].get(key, 0), score)

    # Retain overlap. If the lists largely coincide, take a few more literal
    # matches before stopping, without padding the pool with remote neighbors.
    result = {}
    ranked = {channel: _rank(values, docs) for channel, values in scores.items()}
    for channel, depth in (("english", 9), ("body", 8), ("neighbor", 5)):
        for rank, key in enumerate(ranked[channel][:depth], 1):
            result.setdefault(key, {})[channel] = rank
    for rank in range(9, 17):
        for channel in ("body", "english"):
            if len(result) < 15 and rank <= len(ranked[channel]):
                key = ranked[channel][rank - 1]
                result.setdefault(key, {})[channel] = rank
    return result
