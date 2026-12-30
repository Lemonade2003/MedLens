"""Resolve chunk metadata into source cards for data/qa/basic/index.html."""

from functools import lru_cache
from pathlib import Path
from urllib.parse import quote, urlsplit

from medlens.loading.base import INPUT, NAMES, checksum

_SUFFIX = {
    "medlineplus": ".html",
    "china_web": ".html",
    "international_web": ".html",
    "china_pdf": ".pdf",
    "health3": ".json",
    "ai_curated": ".json",
}


def _text(value) -> str:
    return value.strip() if isinstance(value, str) else ""


def _url(value) -> str:
    if not isinstance(value, str) or any(c.isspace() or not c.isprintable() or c == "\\" for c in value):
        return ""
    try:
        parts = urlsplit(value)
        if parts.scheme not in ("http", "https") or not parts.hostname or parts.username is not None:
            return ""
        if parts.port == 0:  # Reading port also validates malformed or out-of-range ports.
            return ""
    except ValueError:
        return ""
    return value


@lru_cache(maxsize=512)
def _digest(path: Path, mtime_ns: int, size: int) -> str:
    # Adjacent rows of a manual often cite the same large file.
    return checksum(path)


def _local(group: str, name: str, digest: str, page) -> str:
    """Allow only original knowledge files with a matching ingestion checksum."""
    if group not in _SUFFIX or not digest or any(c in name for c in (":", "\\", "\x00")):
        return ""
    parts = name.split("/")
    if name != "ai_curated/corrections.json" and (len(parts) != 3 or parts[1] != "raw"):
        return ""
    if parts[0] != group or not parts[-1].endswith(_SUFFIX[group]):
        return ""
    try:
        root = INPUT.resolve(strict=True)
        target = (root / name).resolve(strict=True)
        if not target.is_relative_to(root / group) or not target.is_file():
            return ""
        stat = target.stat()
        if _digest(target, stat.st_mtime_ns, stat.st_size) != digest:
            return ""
    except (OSError, RuntimeError, ValueError):
        return ""
    href = "../../knowledge/" + quote(name, safe="/")
    if group == "china_pdf" and type(page) is int and page > 0:
        href += f"#page={page}"
    return href


def _locator(m: dict) -> str:
    parts = [_text(m.get("locator"))]
    start, end, table = m.get("row_start"), m.get("row_end"), m.get("table_number")
    if start:
        if table and f"表 {table}" not in parts[0]:
            parts.append(f"表 {table}")
        parts.append(f"行 {start}–{end}" if end and start != end else f"行 {start}")
    elif m.get("chunk_index") and m.get("chunk_count", 1) > 1:
        parts.append(f"片段 {m['chunk_index']}/{m['chunk_count']}")
    heading = _text(m.get("heading"))
    if heading and heading != _text(m.get("title")):
        parts.append(heading)
    return " · ".join(p for p in parts if p)


def source_links(metadata: dict) -> dict[str, str]:
    """Use the ingested provenance, never a link or document name supplied by the model."""
    group = _text(metadata.get("collection"))
    source = _text(metadata.get("organization")) or NAMES.get(group, "")
    locator = _locator(metadata)
    name = _text(metadata.get("path"))
    digest = _text(metadata.get("original_sha256"))
    url = _url(metadata.get("source_url"))
    if group == "ai_curated":
        # A corrected field can live in a different file from the parent row.
        # Show every locator. Never present one member as the source of a mixed record.
        refs = metadata.get("evidence_refs") or []
        source = f"AI 整理稿 · 参考 {source}" if source != NAMES[group] else source
        urls = {_url(r.get("url")) for r in refs}
        files = {(_text(r.get("path")), _text(r.get("sha256"))) for r in refs}
        url = next(iter(urls)) if len(urls) == 1 else ""
        name, digest = next(iter(files)) if len(files) == 1 else ("", "")
        if refs:
            locator = " / ".join(
                dict.fromkeys(
                    f"{_text(r.get('path')).removeprefix('ai_curated/')} · 第 {r['record']} 条"
                    for r in refs
                )
            )
    return {
        "source": source,
        "collection": NAMES.get(group, group),
        "locator": locator,
        "title": _text(metadata.get("title")),
        "url": url,
        "local_href": _local(group, name, digest, metadata.get("page")),
    }
