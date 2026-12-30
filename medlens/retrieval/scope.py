"""Resolve simple, positive source restrictions against the local chunk metadata."""

import re
import unicodedata
from collections import defaultdict
from functools import cache

from medlens.chunking.corpus import CHUNKS
from medlens.loading.base import NAMES, jsonl


class ScopeError(ValueError):
    """The requested scope cannot be represented by exact metadata matches."""


def _normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


@cache
def _catalog():
    # Keep one metadata record per source, never the chunk text.
    records = {}
    by_org = defaultdict(set)
    aliases = {}
    for code, name in NAMES.items():
        aliases[code] = aliases[_normalize(name)] = ("collection", code)
    for item in jsonl(CHUNKS):
        m = item["metadata"]
        sid = m["source_id"]
        if sid in records:
            continue
        records[sid] = {key: m[key] for key in ("source_id", "collection", "organization", "language")}
        aliases[_normalize(sid)] = ("source_id", sid)
        # A citation on an AI note does not make that note an original institutional source.
        if m["collection"] != "ai_curated":
            by_org[m["organization"]].add(sid)

    for org, ids in by_org.items():
        sid = next(iter(ids))
        collection = records[sid]["collection"]
        if collection in ("medlineplus", "health3"):
            target = ("collection", collection)
        elif len(ids) == 1:
            target = ("source_id", sid)
        else:
            target = ("organization", org)
        aliases[_normalize(org)] = aliases[_normalize(org.split("（")[0])] = target

    for short, full in {
        "青岛市第八医院": "青岛市第八人民医院",
        "青岛八医": "青岛市第八人民医院",
        "国家卫健委": "国家卫生健康委员会",
        "cdc": "centers for disease control and prevention",
        "美国疾病控制与预防中心": "centers for disease control and prevention",
        "美国疾控中心": "centers for disease control and prevention",
        "nci": "national cancer institute",
        "国内pdf": "china_pdf",
        "国内 pdf": "china_pdf",
        "国际网页": "international_web",
        "ai整理稿": "ai_curated",
    }.items():
        if full in aliases:
            aliases[short] = aliases[full]

    # Match long names first, with ASCII boundaries so "MedlinePlus" can touch Chinese text.
    alternatives = "|".join(map(re.escape, sorted(aliases, key=len, reverse=True)))
    names = re.compile(r"(?<![a-z0-9_-])(?:" + alternatives + r")(?![a-z0-9_-])")
    return records, aliases, names


_LANGUAGES = {"中文": "zh", "汉语": "zh", "英文": "en", "英语": "en", "english": "en", "chinese": "zh"}
_LANGUAGE = re.compile(
    r"(?:中文|汉语|英文|英语)(?=\s*的?\s*(?:原文|资料|文献|来源|材料|网页|文档|文章|手册|指南|报告))"
    r"|(?:只查|仅查|仅限|只检索|只看|只搜)\s*(?:中文|汉语|英文|英语)(?!名|缩写|全称|解释|回答)"
    r"|\b(?:english|chinese)(?:[- ]language)?\s+(?:sources?|references?|documents?|articles?|materials?)\b"
    r"|\b(?:sources?|references?|documents?|articles?) in (?:english|chinese)\b"
    r"|\blanguage\s*[:=]\s*(?:zh|en|english|chinese)\b"
)
_EXCLUSION = re.compile(
    r"(?:排除|不要|不(?:用|查|看|含|包括)|除了?|\b(?:except|exclude|without|not)\b)[^,。?!]{0,12}§"
)
_UNKNOWN = re.compile(
    r"(?:来源|机构|资料库|source(?:_id)?|collection|organization|language)\s*[:=]\s*[\w-]"
    r"|(?:根据|依据|参考|仅限|只查|只看|只用|只检索|只参考|只引用)[^§,。?!]{1,30}(?:医院|诊所|指南|资料|网站|文献|数据库|来源|研究院|科学院|委员会|协会|组织)"
    r"|[\u4e00-\u9fff]{2,}医院(?:的|发布|提供)|(?:和|或|与|、)[^§,。?!]{1,20}(?:医院|来源|网站)"
    r"|(?:根据|依据|参考|只查|只看|只用|仅限)\s*(?:who|nih|nhs|(?:[a-z0-9_-]+)(?:db|plus))\b"
    r"|(?<![a-z0-9])(?:cn|v2cn|v2ta)-[a-z0-9_-]+"
    r"|\b(?:according to|only (?:use|cite|search)|(?:use|cite|search) only|sources? from) "
    r"(?!(?:sources? from )?(?:the )?§)[a-z0-9]"
    r"|\b[a-z]+ hospital\b"
)


def is_scope_label(text: str) -> bool:
    """A complete source label can be omitted from lexical and semantic qualifiers."""
    label = _normalize(text)
    return label in _catalog()[1] or bool(_LANGUAGE.fullmatch(label))


def resolve_filters(question: str, requested: dict[str, str] | None = None) -> dict[str, str]:
    """Only the original question can authorize a filter. Never widen an unsupported restriction."""
    records, aliases, names = _catalog()
    result = {}

    def add(key, value):
        if result.setdefault(key, value) != value:
            raise ScopeError("暂不支持多个来源或多种资料语言，请指定一个范围。")
        return "§"

    def language(match):
        return add("language", next((v for k, v in _LANGUAGES.items() if k in match[0]), match[0][-2:]))

    text = _normalize(question)
    remaining = _LANGUAGE.sub(language, text)
    remaining = names.sub(lambda m: add(*aliases[m[0]]), remaining)
    if _EXCLUSION.search(remaining) or _UNKNOWN.search(remaining):
        raise ScopeError("无法确认指定的来源或排除条件，请明确一个已收录的来源或资料语言。")

    # Use the model only to flag additional *quoted* source names that local rules missed.
    # An inferred language or an invented name must never restrict an otherwise open query.
    for key, raw in (requested or {}).items():
        value = _normalize(raw)
        if (
            key in ("collection", "organization", "source_id")
            and value
            and value in remaining
            and re.search(r"根据|参考|依据|来源|只查|仅限|只用|只看|\b(?:from|cite|use)\b", remaining)
        ):
            raise ScopeError("指定的来源未匹配到本地资料，请提供完整机构名或来源 ID。")

    if result and not any(all(m[k] == v for k, v in result.items()) for m in records.values()):
        raise ScopeError("本地资料中没有同时满足这些来源和语言条件的记录。")
    return result
