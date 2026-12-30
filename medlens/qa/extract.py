"""Select verbatim evidence intervals. No benchmark labels, translation or LLM calls."""

import itertools
import json
import math
import re
from functools import lru_cache

from medlens.chunking.text import Budget, join
from medlens.cleaning.edits import to_source
from medlens.loading.base import DATA, INPUT, checksum, jsonl, require, sha
from medlens.retrieval.rerank import BGEReranker

from .context import MAX_CHARS, TOP_K
from .links import source_links

LONG = 256
SENTENCE = re.compile(
    r"(?<=[。！？!?])(?:[”’」】])?|(?<!\b[A-Z])(?<!\bDr)(?<!\bMr)(?<!\bvs)\.(?=\s|$)|\n+"
)
ITEM = re.compile(r"(?=[①-⑳])")
FIELD = re.compile(
    r"^(?:项目名称|测定项目|检验项目|项目[（(]|检测项目|英文名称|中文名称|单位|检测方法|方法学|标本类型|样本类型|标本要求)"
)
RANGE = re.compile(r"参考|正常范围|正常值|区间|上下限|单位|年龄|性别|男性|女性")
RANGE_ASK = re.compile(
    r"参考|正常范围|正常值|区间|上下限|单位|reference (?:range|interval)", re.IGNORECASE
)
DEPEND = re.compile(
    r"^(?:它|这些|该|但|否则|然而|此|这|其|其中|因此|所以|除外|注意|不过|[①-⑳]|[•\-]|(?:these|those|this|it|they|such|but|however|except|unless|or|and|if so|in that case)\b)",
    re.IGNORECASE,
)
QUALIFY = re.compile(
    r"^(?:但|否则|然而|除外|注意|不过|(?:but|however|except|unless|in contrast)\b)", re.IGNORECASE
)


FOLLOW = re.compile(r"\b(?:these|those|such)\b|上述|这些|该项|这类", re.IGNORECASE)


def digest(text):
    return sha(text.encode("utf-8"))


@lru_cache(maxsize=2)
def bodies(stage):
    return {r["id"]: r["page_content"] for r in jsonl(DATA / stage / "documents.jsonl")}


def verify_parent(doc):
    m = doc.metadata
    raw = m["original_text"]
    clean = bodies("cleaned")[m["parent_id"]]
    loaded = bodies("loaded")[m["parent_id"]]
    require(
        digest(clean) == m["parent_text_sha256"] and digest(loaded) == m["loaded_sha256"],
        "Changed source text",
    )
    require(
        clean[m["start_char"] : m["end_char"]] == raw
        and doc.page_content == join(m["context_header"], raw)
        and digest(doc.page_content) == m["text_sha256"],
        "Changed chunk",
    )
    prev = -1
    for a, b in m["loaded_spans"]:
        require(0 <= a < b <= len(loaded) and a >= prev, "Invalid parent coordinates")
        prev = b
    require("".join(loaded[a:b] for a, b in m["loaded_spans"]) == raw, "Bad loaded spans")
    return loaded


def units(meta):
    """Return original_text offsets. Never join across a region removed by cleaning."""
    raw = meta["original_text"]
    kind = meta["kind"]
    boundaries = {0, len(raw)}
    cursor = 0
    for u, v in meta["loaded_spans"]:
        cursor += v - u
        boundaries.add(cursor)
    if kind in ("table_row", "grid", "summary", "page") or "|" in raw:
        boundaries.update(m.end() for m in re.finditer("\n+", raw))
        if kind == "table_row":
            boundaries.update(m.start() for m in ITEM.finditer(raw))
    else:
        boundaries.update(m.end() for m in SENTENCE.finditer(raw))
    points = sorted(boundaries)
    spans = []
    for a, b in itertools.pairwise(points):
        s = raw[a:b]
        if not s.strip():
            continue
        a += len(s) - len(s.lstrip())
        b -= len(s) - len(s.rstrip())
        ((lo, hi),) = to_source(meta["loaded_spans"], a, b)
        spans.append(
            {
                "no": len(spans) + 1,
                "start": a,
                "end": b,
                "loaded_start": lo,
                "loaded_end": hi,
                "parent_start": meta["start_char"] + a,
                "parent_end": meta["start_char"] + b,
                "text": raw[a:b],
            }
        )
    require(
        spans and "".join(raw.split()) == "".join("".join(s["text"].split()) for s in spans),
        "Lost text in segmentation",
    )
    return spans


def eligible(m, parts, enabled):
    if not enabled:
        return "baseline"
    if m["token_count"] < LONG:
        return "short"
    if m["kind"] in ("grid", "page", "summary") or "|" in m["original_text"]:
        return "protected"
    if len(parts) <= 3:
        return "few_units"
    return "score"


def choose(question, m, parts, scores):
    """Rank within each passage. Expand the best two anchors before restoring reading order."""
    require(len(parts) == len(scores) and all(map(math.isfinite, scores)), "Bad unit scores")
    order = sorted(range(len(parts)), key=scores.__getitem__, reverse=True)
    text = [s["text"] for s in parts]
    keep = set()
    if m["kind"] == "table_row":
        # Preserve the entire age/sex field. Do not try to infer a cell from a numeric guess.
        fields = {i for i, t in enumerate(text) if FIELD.search(t)}
        ranges = {i for i, t in enumerate(text) if RANGE.search(t.split("\u3000", 1)[0])}
        if RANGE_ASK.search(question):
            if not ranges:
                return set(order), "range_fallback"
            return fields | ranges, "range_fields"
        keep.update(fields)
        anchors = [i for i in order if i not in fields][:2]
        for i in anchors:
            keep.add(i)
            # A numbered item inherits its field label, including the direction of change.
            if re.match(r"[①-⑳]", text[i]):
                header = next((j for j in range(i - 1, -1, -1) if not re.match(r"[①-⑳]", text[j])), None)
                if header is None:
                    return set(order), "label_fallback"
                keep.add(header)
            if RANGE.search(text[i]):
                keep.update(ranges)
        return keep, "table_fields"
    for i in order[:2]:
        a, b = max(i - 1, 0), min(i + 2, len(parts))
        while a > 0 and (DEPEND.search(text[a]) or text[a - 1].endswith((":", "："))):
            a -= 1
        # Keep following qualifications and references even when a verb precedes "these".
        while b < len(parts) and (
            QUALIFY.search(text[b]) or FOLLOW.search(text[b][:72]) or text[b - 1].endswith((":", "："))
        ):
            b += 1
        keep.update(range(a, b))
    return keep, "sentence_window"


def visible_ranges(raw, parts):
    """Merge adjacent retained units only for measurement, never for quotation."""
    segments = []
    for p in parts:
        a, b = p["start"], p["end"]
        if segments and not raw[segments[-1][1] : a].strip():
            segments[-1][1] = b
        else:
            segments.append([a, b])
    return segments


def passage(m, parts):
    raw = m["original_text"]
    return join(m["context_header"], "\n".join(raw[a:b] for a, b in visible_ranges(raw, parts)))


def verify_spans(source):
    raw = source["raw"]
    require(digest(raw) == source["raw_sha256"], "Changed source body")
    parent = source["parent_id"]
    loaded = bodies("loaded")[parent]
    clean = bodies("cleaned")[parent]
    require(
        digest(clean) == source["parent_text_sha256"] and digest(loaded) == source["loaded_sha256"],
        "Stale parents",
    )
    require(
        clean[source["start_char"] : source["start_char"] + len(raw)] == raw
        and digest(join(source["header"], raw)) == source["text_sha256"],
        "Source no longer matches the chunk",
    )
    last = 0
    for p in source["spans"]:
        a, b = p["start"], p["end"]
        require(
            0 <= last <= a < b <= len(raw) and raw[a:b] == p["text"] and p["text"].strip(),
            "Changed evidence",
        )
        require(
            p["parent_start"] == source["start_char"] + a
            and p["parent_end"] == source["start_char"] + b
            and clean[p["parent_start"] : p["parent_end"]] == p["text"],
            "Broken parent link",
        )
        require(
            to_source(source["loaded_spans"], a, b) == [[p["loaded_start"], p["loaded_end"]]]
            and loaded[p["loaded_start"] : p["loaded_end"]] == p["text"],
            "Broken loaded link",
        )
        last = b


def message(question, sources):
    # Only this allowlist reaches the LLM. No paths, retrieval scores, raw unselected text or labels.
    evidence = [
        {
            "source": s["source"],
            "title": s["title"],
            "locator": s["locator"],
            "heading": s["header"],
            "spans": {p["ref"]: p["text"] for p in s["spans"]},
        }
        for s in sources
    ]
    # Preserve passage order, including S1.9 before S1.10.
    return json.dumps(
        {"question": question, "evidence": evidence}, ensure_ascii=False, separators=(",", ":")
    )


class Extractor:
    def __init__(self, scorer=None):
        self.scorer = scorer if scorer is not None else BGEReranker()
        self.budget = Budget()

    def build(self, question, hits, *, compress=True, max_chars=MAX_CHARS):
        require(question.strip() and len(message(question, [])) <= max_chars, "Invalid question")
        planned = []
        pairs = []
        seen = set()
        for d in hits:
            m = d.metadata
            if d.id in seen or d.page_content in seen:
                continue
            seen.update((d.id, d.page_content))
            verify_parent(d)
            parts = units(m)
            mode = eligible(m, parts, compress)
            begin = len(pairs)
            if mode == "score":
                pairs.extend(join(m["context_header"], s["text"]) for s in parts)
            planned.append((d, parts, mode, begin, len(pairs)))
            if len(planned) == TOP_K:
                break
        scores = self.scorer.score(question, pairs) if pairs else []
        require(len(scores) == len(pairs), "Missing scores")
        sources = []
        for d, parts, mode, a, b in planned:
            m = d.metadata
            ref = f"S{len(sources) + 1}"
            chosen = parts
            if mode == "score":
                selected, mode = choose(question, m, parts, scores[a:b])
                chosen = [p for i, p in enumerate(parts) if i in selected]
                if not chosen or self.budget.count(passage(m, chosen)) >= m["token_count"]:
                    chosen, mode = parts, "no_gain"
            for p in chosen:
                p["ref"] = f"{ref}.{p['no']}"
            links = source_links(m)
            if not links["local_href"]:
                refs = m.get("evidence_refs", [])
                require(m["collection"] == "ai_curated" and refs, "Missing local original")
                for r in refs:
                    path = (INPUT / r["path"]).resolve()
                    require(
                        path.is_relative_to(INPUT.resolve()) and checksum(path) == r["sha256"],
                        "Bad AI source",
                    )
            s = {
                "ref": ref,
                "id": d.id,
                **links,
                "header": m["context_header"],
                "raw": m["original_text"],
                "raw_sha256": digest(m["original_text"]),
                "spans": chosen,
                "unit_count": len(parts),
                "policy": mode,
                "tokens_before": m["token_count"],
                "tokens": self.budget.count(passage(m, chosen)),
                "rerank_rank": m["rerank"]["rank"],
                "mmr_rank": m.get("mmr", {}).get("rank"),
                **{
                    k: m[k]
                    for k in (
                        "parent_id",
                        "start_char",
                        "loaded_spans",
                        "text_sha256",
                        "original_sha256",
                        "parent_text_sha256",
                        "loaded_sha256",
                        "kind",
                        "path",
                    )
                },
            }
            verify_spans(s)
            if len(message(question, [*sources, s])) > max_chars:
                break
            sources.append(s)
        prompt = message(question, sources)
        return {
            "question": question,
            "sources": sources,
            "prompt": prompt,
            "context_chars": len(prompt),
            "scored_units": len(pairs),
        }
