"""Local HTML snapshots. Scope before parsing to avoid site chrome and unrelated links."""

import os
import re
from collections import Counter
from io import BytesIO

from bs4 import BeautifulSoup, Comment, Doctype, NavigableString

from .base import SourceLoader, clean, require

# Explicit high precision selectors for government and hospital article templates.
CN = {
    "luohe": ".article_article .article",
    "suzhou": ".dis_bd",
    "wh-ald": ".psgCont",
    "wh-sex": ".psgCont",
    "leshan": "#text",
    "fs-hbv": "#news_content",
    "sh-trab": ".snr",
    "fz-hbv": ".TRS_Editor",
    "zk-hbv": "#articleDetail",
    "hz-check": ".zhengwen",
    "xa-check": ".main-content-box",
    "cd-cbc": ".edit-content",
    "ivd-cbc": ".ny_conmain",
}
EN = {
    "hbcohort": ".core-concepts-text",
    "tg-nhs": "article.standard-content",
    "trablon": "article.entry-content",
    "trabnhs": ".resource-page",
    "hbscreen": ".syndicate",
}
RULES = {
    "niddk": [".health-detail-content"],
    "cdc": [".cdc-dfe-body__center", "main .col.content", ".syndicate"],
    "nci": ["article"],
}
REMOVE = "script, style, nav, footer, noscript, iframe, aside, svg, button, input, select, textarea, .breadcrumb, .social-share, .share, .print, .page-tools, .pagination, .cdc-page-offset, .cdc-page-title-bar, .cdc-page-section-nav, .related-links, [role=navigation], .page-sharing, .newstitle, .cgdp-blog-subscribe-link, .title-bar, .print-link, .tp-related-pages, .tp-on-this-page, .page-navigation, .download-container, .links-options, .modal-footer"
BLOCKS = {
    "div",
    "p",
    "li",
    "ul",
    "ol",
    "article",
    "section",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "dl",
    "dt",
    "dd",
    "blockquote",
    "pre",
    "br",
    "hr",
    "figure",
    "figcaption",
    "address",
    "details",
    "summary",
}


def grid(table):
    """Retain span coordinates in addition to the readable text; never broadcast merged cells."""
    out = []
    for row in table.find_all("tr"):
        if row.find_parent("table") is not table:
            continue
        cells = []
        for td in row.find_all(["th", "td"], recursive=False):

            def span(key, td=td):
                s = td.get(key, "1")
                return int(s) if str(s).isdigit() else 1

            cells.append(
                {
                    "text": clean(td.get_text(" ", strip=True)),
                    "header": td.name == "th",
                    "rows": span("rowspan"),
                    "cols": span("colspan"),
                }
            )
        if cells:
            out.append(cells)
    return out


def sanitize(node):
    for t in node.select(REMOVE):
        if t.parent:
            t.decompose()
    for t in node.find_all(string=lambda s: isinstance(s, (Comment, Doctype))):
        t.extract()
    for t in node.find_all("img"):
        alt = clean(t.get("alt"))
        t.replace_with(" " + alt + " " if alt and alt.lower() not in ("image", "icon") else "")


def sections(node, title):
    """Read DOM in order. Emit text and tables once. Inline markup retains its punctuation."""
    buf = []
    tables = []
    heading = title

    def parts(e):
        if isinstance(e, NavigableString):
            yield "text", str(e)
        elif e.name in ("h2", "h3", "h4"):
            yield "heading", clean(e.get_text(" ", strip=True))
        elif e.name == "table":
            data = grid(e)
            if data:
                yield "table", data
        else:
            if e.name in BLOCKS:
                yield "break", None
            for a in e.children:
                yield from parts(a)
            if e.name in BLOCKS:
                yield "break", None

    def finish():
        return "\n".join(x for s in "".join(buf).splitlines() if (x := clean(s)))

    for tag, x in parts(node):
        if tag == "heading" and x:
            body = finish()
            if body:
                yield heading, body, tables
            buf = []
            tables = []
            heading = x
        elif tag == "table":
            tables.append(x)
            buf.append("\n" + "\n".join(" | ".join(c["text"] for c in row) for row in x) + "\n")
        elif tag == "break":
            buf.append("\n")
        elif tag == "text":
            buf.append(x.replace("\n", " ").replace("\r", " "))
    body = finish()
    if body:
        yield heading, body, tables


def elements(node):
    # v1 reads local HTML without running an OCR model or downloading NLTK packs.
    os.environ["AUTO_DOWNLOAD_NLTK"] = "false"
    from langchain_unstructured import UnstructuredLoader

    payload = (
        '<!doctype html><html lang="zh"><meta charset="utf-8"><body>' + str(node) + "</body></html>"
    )
    loader = UnstructuredLoader(
        file=BytesIO(payload.encode()),
        metadata_filename="article.html",
        content_type="text/html",
        encoding="utf-8",
        languages=["zho"],
        partition_via_api=False,
        html_parser_version="v1",
        image_alt_mode=None,
    )
    return [
        (d.metadata.get("category", "Text"), clean(d.page_content))
        for d in loader.lazy_load()
        if clean(d.page_content)
    ]


class WebLoader(SourceLoader):
    def __init__(self, inv, group):
        super().__init__(inv)
        self.group = group

    def lazy_load(self):
        for r in self.inv.groups[self.group]:
            path = self.root / r["path"]
            raw = path.read_bytes()
            try:
                text = raw.decode("utf-8-sig")
                encoding = "utf-8"
            except UnicodeDecodeError:
                text = raw.decode("gb18030")
                encoding = "gb18030"
            soup = BeautifulSoup(text, "lxml")
            if self.group == "medlineplus":
                yield from self.medline(r, soup, encoding)
            else:
                yield from self.other(r, soup, path.stem, encoding)

    def medline(self, r, soup, encoding):
        heading = soup.select_one("article h1")
        require(heading and clean(heading.get_text()) == clean(r["title"]), r["path"])
        blocks = soup.select("article .mp-content:not(.mp-refs)")
        count = 0
        for idx, node in enumerate(blocks, 1):
            sanitize(node)
            h = node.find("h2")
            if not h or clean(h.get_text()).lower() == "references":
                self.inv.issue(r["doc_id"], idx, "excluded_non_body")
                continue
            title = clean(h.get_text())
            h.decompose()
            for sub in node.find_all(["h2", "h3", "h4"]):
                sub.name = "p"
            docs = list(sections(node, title))
            require(len(docs) == 1, (r["path"], idx))
            _, body, tables = docs[0]
            count += 1
            yield self.document(
                r,
                idx,
                body,
                heading=title,
                kind="section",
                locator=f"第 {idx} 节",
                parser="BeautifulSoup · MedlinePlus",
                tables=tables,
                selector="article .mp-content:not(.mp-refs)",
                section=idx,
                encoding=encoding,
            )
        require(count, r["path"])

    def other(self, r, soup, name, encoding):
        cn = self.group == "china_web"
        choices = (
            [CN.get(name), ".v_news_content", "#zoom", ".wp_articlecontent"]
            if cn
            else [EN.get(name), *RULES.get(r["source"], []), "main", "article"]
        )
        selector = next((s for s in choices if s and soup.select_one(s)), None)
        require(selector, "No article selector: " + name)
        node = soup.select_one(selector)
        sanitize(node)
        for x in node.select(
            "h1,.page-share,.cdc-onthispage,.cdc-dfe-body__right,.page-last-reviewed,.cdc-page-footer"
        ):
            if x.parent:
                x.decompose()
        if r["source"] == "cdc":
            for anchor in node.select("a"):
                if clean(anchor.get_text()) in {"Top of Page", "Next", "Previous"}:
                    anchor.decompose()
            for head in node.select(".card-header"):
                if clean(head.get_text()) == "Pages in this Section":
                    head.parent.decompose()
        if r["source"] == "niddk":
            lead = node.find("p")
            if lead and clean(lead.get_text()).lower() in {"on this page:", "in this section:"}:
                toc = lead.find_next_sibling()
                if toc and toc.name == "ul":
                    toc.decompose()
                    lead.decompose()
        if name == "qh-cbc":
            ps = node.find_all("p")
            first = next(i for i, p in enumerate(ps) if clean(p.get_text()) == "常见检验结果的临床意义")
            stop = next(
                i
                for i, p in enumerate(ps)
                if i > first and clean(p.get_text()).startswith("药物基本知识")
            )
            node = BeautifulSoup(
                "<div>" + "".join(str(p) for p in ps[first:stop]) + "</div>", "lxml"
            ).div
            selector += f" · p[{first}:{stop}]"
        dom = list(sections(node, r["title"]))
        require(dom, (name, "no article text"))
        info = {}
        parser = "BeautifulSoup · site"
        if cn:
            els = elements(node)
            info["element_types"] = dict(Counter(t for t, _ in els))
            info["element_count"] = len(els)

            # Use element text only when nothing lexical was lost, added or reordered.
            # DOM tables and native section titles take priority.
            def flat(s):
                return re.sub(r"\s+", "", s)

            combined = "\n".join(v for _, v in els)
            if len(dom) == 1 and not dom[0][2] and flat(combined) == flat(dom[0][1]):
                parser = "Unstructured · local"
                dom = [(dom[0][0], combined, [])]
            else:
                parser = "DOM · Unstructured cross-check"
                info["dom_reason"] = (
                    "table" if any(t for _, _, t in dom) else "headings" if len(dom) > 1 else "text_diff"
                )
        for idx, (head, body, tables) in enumerate(dom, 1):
            flags = []
            if len(body) < 15:
                flags.append("short_section")
            if len(body) > 200 and body.count("|") > 25 and tables:
                flags.append("check_web_table")
            yield self.document(
                r,
                idx,
                body,
                heading=head,
                kind="article",
                locator=f"{name} · 第 {idx} 段",
                parser=parser,
                selector=selector,
                section=idx,
                encoding=encoding,
                tables=tables,
                flags=flags,
                **info,
            )
