"""Exact, one-hop query expansion from the local, screened terminology snapshot."""

import csv
import re
import unicodedata
from collections import defaultdict
from functools import cache
from typing import Literal

from pydantic import BaseModel, Field

from .tokenizer import SYNONYMS, _records


class TermMatch(BaseModel):
    """Only add expansions to a query. A matched concept has no safe addition.

    Ambiguous terms need context. Blocked terms are known but ineligible for lookup.
    Unknown terms are absent from the snapshot.
    """

    original: str
    concept_id: str | None = None
    canonical_zh: str | None = None
    canonical_en: str | None = None
    abbreviations: list[str] = Field(default_factory=list)
    expansions: list[str] = Field(default_factory=list)
    status: Literal["expanded", "matched", "ambiguous", "blocked", "unknown"]


def _key(text: str) -> str:
    # Match dictionary keys without stripping signs, counts (#), ratios (/) or percentages.
    compact = "".join(unicodedata.normalize("NFKC", text).casefold().split())
    return re.sub(r"(?<=[\w'])[-‐‑‒–−﹣](?=\w)", "", compact)


@cache
def _index():
    with (SYNONYMS / "ambiguous_terms.csv").open(encoding="utf-8-sig", newline="") as stream:
        ambiguous = {row["term_key"] for row in csv.DictReader(stream)}
    concepts = {}
    known = set()
    for row in _records(SYNONYMS / "concepts.jsonl"):
        names = row["canonical_name_zh"], row["canonical_name_en"]
        known.update(_key(name) for name in names if name)
        if row["query_scope"] == "standard_candidate":
            concepts[row["concept_id"]] = names

    lookup = {}
    aliases = defaultdict(list)
    for row in _records(SYNONYMS / "aliases.jsonl"):
        key, cid = row["term_key"], row["concept_id"]
        known.add(_key(row["alias"]))
        # relation=expand_only requires an independently confirmed specimen and measurement.
        # A free-text term alone cannot satisfy that condition or identify the concept in reverse.
        if (
            cid in concepts
            and row["can_expand"] is True
            and row["direction"] == "expand_only"
            and row["relation"] == "query"
        ):
            if lookup.setdefault(key, cid) != cid:
                ambiguous.add(key)
            aliases[cid].append((key, row["type"], row["alias"]))
    return ambiguous, known, concepts, lookup, aliases


def resolve_term(text: str) -> TermMatch:
    """Resolve a single extracted term. Never infer a concept from a substring or report label."""
    key = _key(text)
    ambiguous, known, concepts, lookup, aliases = _index()
    if key in ambiguous:
        return TermMatch(original=text, status="ambiguous")
    if key not in lookup:
        return TermMatch(original=text, status="blocked" if key in known else "unknown")

    cid = lookup[key]
    approved = [(k, kind, name) for k, kind, name in aliases[cid] if k not in ambiguous]
    names = {name for _, _, name in approved}
    zh, en = (name if name in names else None for name in concepts[cid])
    abbr = {}
    english, chinese = [], []
    for k, kind, name in approved:
        if kind == "abbr":
            if k not in abbr or name == en:
                abbr[k] = name
        elif k != key and kind == "en":
            english.append(name)
        elif k != key and kind == "zh" and name != zh and re.fullmatch(r"[\u3400-\u9fff]+", name):
            chinese.append(name)

    # Prefer a standalone English name and one short Chinese synonym over repeated bilingual labels.
    base = _key((en or "").partition(" (")[0])
    short_en = min(english, default=None, key=lambda name: (_key(name) != base, "(" in name))
    short_zh = min(chinese, default=None, key=len)
    # E.g. prefer HbA1c to A1C, and ALT to ALAT when starting from the Chinese name.
    abbreviations = sorted(abbr.values(), key=lambda a: len((en or "").partition(a)[0]))
    short_abbr = next((a for a in abbreviations if _key(a) != key), None)
    extras = {}
    for name in (zh, short_abbr, short_en, short_zh):
        if name and _key(name) != key:
            extras.setdefault(_key(name), name)
    return TermMatch(
        original=text,
        concept_id=cid,
        canonical_zh=zh,
        canonical_en=en,
        abbreviations=abbreviations,
        expansions=list(extras.values()),
        status="expanded" if extras else "matched",
    )
