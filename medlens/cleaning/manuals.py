"""Local PDF template checks and table field policy. Never drop a page's sibling rows."""

import re
from collections import defaultdict

import pymupdf

from medlens.loading.base import INPUT, checksum, clean, require, under

ADMIN = {"收费（元）", "出报告时间", "开放时间", "电话", "实验室所在位置", "报告时限", "有效期"}
ITEM = {"项目名称", "组合/分类", "包含项目", "类别", "项目组合", "测定项目（缩写）", "序号"}
FOOTER = re.compile(r"^咨询电话\s*[:：].*【返回目录】\s*\d*$")


def fingerprint(s):
    return re.sub(r"\d+", "#", clean(s))


def footer_positions(records):
    """Verify a repeated footer in the original page geometry, not just by a keyword."""
    files = {
        d.metadata["path"]: d.metadata["original_sha256"]
        for d in records
        if d.metadata["collection"] == "china_pdf"
    }
    valid = set()
    for name, digest in files.items():
        src = under(INPUT, name)
        require(checksum(src) == digest, "PDF changed since loading " + name)
        locations = defaultdict(set)
        with pymupdf.open(src) as pdf:
            for pg in pdf:
                for block in pg.get_text("blocks"):
                    line = clean(block[4])
                    if block[1] >= pg.rect.height * 0.86 and FOOTER.fullmatch(line):
                        locations[fingerprint(line)].add(pg.number + 1)
            for template, pages in locations.items():
                if len(pages) >= max(3, len(pdf) * 0.25):
                    valid.update((name, page, template) for page in pages)
    return valid


def pdf_page(e, positions):
    m = e.m
    doc = m["doc_id"]
    p = m["page"]
    if "front_matter" in m["review_flags"]:
        e.role = "front_matter"
        e.mark("front_matter")
        return
    if doc == "cn-qd8":
        if re.match(r"^目\s*录", e.text) and re.search(r"\.{8}", e.text):
            e.mark("contents")
            return
        for line in e.lines:
            if (m["path"], p, fingerprint(line.group())) in positions:
                e.drop(line, "repeated_footer")
        text, _ = e.slice()
        if p in range(5, 96) and all(
            re.fullmatch(
                r"(?:.{0,22}检验项目|附录|附录1：|检验科外送项目清单|第[一二]部分.*|[1-6]、急诊检验部分)",
                s.strip(),
            )
            for s in text.splitlines()
        ):
            e.mark("section_label")
        elif p in range(76, 81):
            for line in e.lines[:2]:
                if line.group() in ("微生物部分检验项目", "微生物检验项目"):
                    e.drop(line, "section_label")
            e.role = "specimen_guidance"
        elif p >= 96:
            e.role = "specimen_workflow"
            if p == 96:
                e.cut(e.text.index("1.目的"), e.text.index("5.要求"), "administrative_field")
                e.cut(
                    e.text.index("1）医师在门诊HIS"),
                    e.text.index("3）样本采集人员"),
                    "administrative_field",
                )
            if p == 99:
                e.cut(
                    e.text.index("2、如果标本已经签收"),
                    e.text.index("3、如果原始标本"),
                    "administrative_field",
                )
            if p == 97:
                e.cut(e.text.index("5)采集完成后"), e.text.index("7)配送人员"), "administrative_field")
            for line in e.lines:
                if re.fullmatch(r"附录\d*[:：]?|QDBY-JYK-ZD-\d+", line.group()):
                    e.drop(line, "document_control")
    elif doc == "cn-shaoxing":
        # Table rows are loaded separately. The accompanying text is a repeating
        # chapter header plus a list of numbered section labels in this edition.
        for line in e.lines:
            if line.group().startswith("第九章 主要项目生物参考区间及意义一览表"):
                e.drop(line, "repeated_header")
        rest, _ = e.slice()
        if all(re.fullmatch(r"\d+(?:\.\d+)*\s+.{1,39}", s) for s in rest.splitlines()):
            e.mark("section_label")
        else:
            e.mark("check_page_context", "review")
    elif doc == "cn-sysu7":
        for line in e.lines:
            if line.group().startswith("中山大学附属第七医院检验科样本采集及服务手册"):
                e.drop(line, "repeated_header")
        rest, _ = e.slice()
        if not rest:
            e.mark("section_label")
        elif rest.startswith("参考文献"):
            e.mark("bibliography")
        else:
            e.mark("unattached_table_note", "review")
    elif doc.startswith("cn-bd-"):
        if e.text.startswith("备注：表中"):
            e.mark("source_note")
        elif re.fullmatch(
            r"(?:第二节\s*)?检验项目参考区间、可报告区间、检测方法及临床意义(?:\s+1\.临检组检验项目)?|\d\..{1,8}组检验项目",
            e.text,
        ):
            e.mark("section_label")
        else:
            e.mark("check_page_context", "review")
    elif re.match(r"^参\s*考\s*文\s*献", e.text):
        e.mark("bibliography")


def pdf_table(e):
    m = e.m
    headers = m["headers"]
    if "电话" in headers and "实验室所在位置" in headers:
        e.role = "contact"
        e.mark("contact_directory")
        return
    if (
        m["doc_id"] == "cn-qd8"
        and m["page"] == 15
        and m["table"] == 1
        and 17 <= m["row"] <= 22
        and e.text.startswith("列7")
    ):
        e.mark("contact_note")
        return
    active = {}
    values = []
    for j, (h, v) in enumerate(zip(headers, m["values"]), 1):
        if not v:
            continue
        label = h or "列" + str(j)
        values.append((label, v))
    require(len(values) == len(e.lines), ("Unexpected multi-line cell", e.id))
    for (h, v), line in zip(values, e.lines):
        require(line.group() == h + "\u3000" + v, ("Cell alignment", e.id))
        if h in ADMIN:
            e.drop(line, "price" if "收费" in h else "administrative_field")
        elif h == "列7" and v == "注意事项：":
            e.drop(line, "contact_note")
        elif h == "结果上报" and re.search(r"注：15[:：]00 前送达的标本", v):
            remain = v.split("注：15", 1)[0].rstrip()
            if remain:
                e.cut(line.start() + len(h) + 1 + len(remain), line.end(), "administrative_field")
                active[h] = remain
            else:
                e.drop(line, "administrative_field")
        elif h == "备注" and (match := re.search(r"，接收标本时间截止[^；]+点出\s*报告(?=；)", v)):
            start = line.start() + len(h) + 1
            e.cut(start + match.start(), start + match.end(), "administrative_field")
            active[h] = v[: match.start()] + v[match.end() :]
        else:
            active[h] = v
    # Headers & coordinates in the raw parent retain their original column numbers.
    e.m["values"] = [
        active.get(h or "列" + str(i), "") for i, (h, v) in enumerate(zip(headers, m["values"]), 1)
    ]
    flags = m["review_flags"]
    if not active:
        e.mark("administrative_only")
    elif set(active) <= ITEM:
        if set(active) == {"项目组合"} and "——" in active["项目组合"]:
            e.mark("section_label")
        else:
            e.role = "catalog_entry"
            e.mark("name_only")
    elif "missing_name" in flags:
        e.mark("unresolved_row", "review")
    elif all(
        v in {"不适用", "/", "—", "-", "无", "——", "（操作规程）", "（试剂说明书）"}
        for h, v in active.items()
        if h not in ITEM
    ):
        e.mark("incomplete_record", "review")
    elif "catalog_only" in flags:
        e.role = "specimen_guidance"
    elif any("临床意义" in h for h in active):
        e.role = "clinical_significance"
    else:
        e.role = "lab_record"


def manual(e, positions):
    kind = e.m["kind"]
    if kind == "page":
        pdf_page(e, positions)
    elif kind == "table_row":
        pdf_table(e)
    elif kind == "grid" and re.search(r"收费|出报告时间|咨询电话", e.text):
        e.mark("unresolved_grid", "review")
