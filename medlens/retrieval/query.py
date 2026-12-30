"""Build separate lexical and semantic inputs from a single extraction."""

import re
import unicodedata
from typing import Literal

from openai import OpenAIError
from pydantic import BaseModel

from medlens.llm import ConfigurationError, chat

from .parse import Direction, Extraction, Intent, extract, parser
from .scope import is_scope_label, resolve_filters
from .terms import TermMatch, resolve_term

# Short labels for BM25; a natural predicate for the simplest Chinese dense queries.
_LABELS = {
    "definition": ("定义", "definition", "是什么？"),
    "physiology": ("生理意义", "function", "反映什么，有什么生理意义？"),
    "purpose": ("检测 用途", "test purpose", "检测有什么用途？"),
    "abnormal_meaning": ("意义", "meaning", "意味着什么？"),
    "abnormal_cause": ("原因", "causes", "可能有哪些原因？"),
    "reference_range": ("参考范围", "reference range", "的参考范围是多少？"),
    "specimen": ("标本", "specimen", "检测需要采集什么类型的标本？"),
    "preparation": ("检测 准备", "preparation", "检测前需要做哪些准备？"),
    "comparison": ("区别", "difference", ""),
    "discovery": ("检查", "tests", ""),
    "other": ("", "", ""),
}
_DIRECTION = {
    "high": ("升高", "high", r"高|升|增多|↑|\b(?:high|raised|elevated|increased)\b"),
    "low": ("降低", "low", r"低|降|减少|↓|\b(?:low|reduced|decreased)\b"),
    "positive": ("阳性", "positive", r"阳性|\bpositive\b|\(\+\)"),
    "negative": ("阴性", "negative", r"阴性|\bnegative\b|\(-\)"),
}
_NEGATION = re.compile(r"并非|未|无|不|没有|\b(?:not|no|without|neither)\b", re.IGNORECASE)


class ResolvedEntity(TermMatch):
    direction: Direction | None


class MedicalQuery(BaseModel):
    original_query: str
    entities: list[ResolvedEntity]
    intents: list[Intent]
    qualifiers: list[str]
    filters: dict[str, str]
    sparse_query: str
    dense_query: str
    mode: Literal["structured", "fallback", "original"]
    fallback_reason: str | None = None


def _normalize(value):
    return unicodedata.normalize("NFKC", value).casefold()


def _quoted(span, normalized):
    # ALT must not match the middle of an English word.
    part = re.escape(_normalize(span))
    if part[0].isascii() and part[0].isalnum():
        part = r"(?<![a-z0-9])" + part
    if part[-1].isascii() and part[-1].isalnum():
        part += r"(?![a-z0-9])"
    return re.search(part, normalized) is not None


def _original(question, filters, reason=None):
    return MedicalQuery(
        original_query=question,
        filters=filters,
        entities=[],
        intents=[],
        qualifiers=[],
        sparse_query=question,
        dense_query=question,
        mode="fallback" if reason else "original",
        fallback_reason=reason,
    )


def _unique(items):
    out = {}
    for item in items:
        if item:
            out.setdefault(_normalize(item), item)
    return list(out.values())


def _entity_issue(text, entities):
    """Reject common dropped modifiers and obvious direction swaps in adjacent clauses."""
    remainder = text
    for entity in entities:
        name = _normalize(entity.name)
        remainder = remainder.replace(name, "")
        if re.search(r"(?:直接|间接|游离|结合|非结合|尿|微量)" + re.escape(name), text):
            return "partial_entity"
    for entity in entities:
        name = _normalize(entity.name)
        if entity.direction and not re.search(_DIRECTION[entity.direction][2], remainder):
            return "unverified_direction"
        adjacent = re.search(
            re.escape(name) + r"\s*(?:水平|结果)?\s*(偏高|升高|偏低|降低|阳性|阴性|↑|↓)", text
        )
        if adjacent and not any(
            key == entity.direction and re.search(spec[2], adjacent[1])
            for key, spec in _DIRECTION.items()
        ):
            return "direction_mismatch"
    if (
        re.search(
            r"升高|偏高|偏低|降低|下降|阳性|阴性|[↑↓]|\b(?:high|low|positive|negative)\b", remainder
        )
        and not any(e.direction for e in entities)
        and not _NEGATION.search(text)
    ):
        return "missing_direction"
    return None


def compose(question: str, parsed: Extraction, *, expand: bool = True) -> MedicalQuery:
    """Offline, deterministic part. Scope errors must reach the caller, including on fallback."""
    filters = resolve_filters(question, parsed.filters.model_dump(exclude_none=True))
    text = _normalize(question)
    spans = [e.name for e in parsed.entities] + parsed.qualifiers
    if not spans or not all(_quoted(s, text) for s in spans):
        return _original(question, filters, "missing_or_unquoted_span")
    if issue := _entity_issue(text, parsed.entities):
        return _original(question, filters, issue)
    intents = _unique(parsed.intents)
    # The model can repeat the hospital as both a qualifier and a metadata restriction.
    qualifiers = _unique(q for q in parsed.qualifiers if not filters or not is_scope_label(q))
    if not parsed.entities and not qualifiers:
        return _original(question, filters, "missing_topic")
    chinese = bool(re.search(r"[\u3400-\u9fff]", question))
    lang = 0 if chinese else 1
    entities, words = [], []
    for e in parsed.entities:
        match = resolve_term(e.name)
        entities.append(ResolvedEntity(**match.model_dump(), direction=e.direction))
        words.append(e.name)
        if expand:
            # Add one verified name, not the entire synonym list.
            choices = match.expansions
            if not chinese:
                choices = [x for x in choices if x.isascii()] or choices
            words.extend(choices[:1])
        if e.direction:
            words.append(_DIRECTION[e.direction][lang])
    words.extend(qualifiers)
    words.extend(_LABELS[i][lang] for i in intents)
    sparse = " ".join(_unique(words))
    dense = question
    # Preserve the literal wording whenever a template could lose a comparison, number or condition.
    if len(entities) == 1 and len(intents) == 1 and not qualifiers and chinese:
        entity = entities[0]
        predicate = _LABELS[intents[0]][2]
        subject = entity.original
        if expand and entity.expansions:
            subject += f"（{entity.expansions[0]}）"
        if entity.direction:
            subject += _DIRECTION[entity.direction][0]
        rest = text.replace(_normalize(entity.original), "")
        if predicate and not re.search(
            r"\d|空腹|餐后|孕|儿童|成人|血清|血浆|尿|多久|何时|如何|怎么测", rest
        ):
            dense = subject + predicate
    if _NEGATION.search(question) or "other" in intents:
        sparse = dense = question
    return MedicalQuery(
        original_query=question,
        entities=entities,
        intents=intents,
        qualifiers=qualifiers,
        filters=filters,
        sparse_query=sparse,
        dense_query=dense,
        mode="structured",
    )


def build_query(
    question: str, *, chain=None, expand: bool = True, offline: bool = False
) -> MedicalQuery:
    """At most one model call. Inject a prebuilt parser to reuse a client across questions."""
    question = question.strip()
    if not 1 <= len(question) <= 1000:
        raise ValueError("问题长度须在 1 至 1000 字符之间。")
    filters = resolve_filters(question)
    if offline:
        return _original(question, filters)
    try:
        if chain is None:
            with chat() as model:
                parsed = extract(parser(model), question)
        else:
            parsed = extract(chain, question)
    except ConfigurationError:
        return _original(question, filters, "configuration")
    except (OpenAIError, TimeoutError) as exc:
        status = getattr(exc, "status_code", None)
        return _original(question, filters, f"http_{status}" if status else type(exc).__name__)
    except ValueError:
        return _original(question, filters, "invalid_structured_output")
    return compose(question, parsed, expand=expand)
