"""Website-specific template, contact, reference and table cleaning."""

import re

from medlens.chunking.tables import columns, html_text
from medlens.loading.base import require

from .manuals import ADMIN

MED_NAV = re.compile(
    r"^Learn more about laboratory tests, references? ranges, (?:and )?understanding results\.?$",
    re.IGNORECASE,
)
NAV = re.compile(
    r"^(?:Top|Back to top|Return to top|Download|Print|Share|Skip to main content|Learn more about viral hepatitis serology\.|Read more on the rationale for the new recommendations\.)$",
    re.IGNORECASE,
)
BYLINE = re.compile(
    r"^(?:作者[：:]|来源[：:]|医学指导[：:]|文字来源[：:]|供稿[：:]|（审读人：|图片来源于网络|图片(?:\d+\.png)?$|血液研究室（血型参比室） 于|文章仅用于公益科普及学术交流)"
)
CONTACT = re.compile(r"^(?:如有疑问，请拨打检验科|联系方式[：:]|详情可咨询医学检验科|咨询预约电话)")
PURE = {
    "Acknowledgments",
    "Acknowledgements",
    "Contributors",
    "Selected References",
    "Citations",
    "Additional References",
    "Resources",
    "Other resources",
    "Turnaround Times",
    "Turnaround times",
}
# These site-specific anchors have been reviewed against the local source snapshots.
TAIL = {
    "v2cn-sh-trab:1": ("通过以上的介绍，希望大家能对甲状腺功能报告", "promotion"),
    "v2cn-gx-trab:1": ("广西科技大学第一附属医院医学检验科甲状腺功能检测", "promotion"),
    "v2cn-sd-trab:4": ("临床检验科是集临床、科研与教学职能", "promotion"),
    "v2cn-bj-ca:1": ("注：本文仅限于公益科普及学术交流", "publication_note"),
    "cn-wh-ald:1": ("六、检测及报告时间", "administrative_field"),
    "cn-wh-sex:1": ("七、检测及报告时间", "administrative_field"),
    "v2ta-trablon:1": ("Accreditation", "administrative_field"),
    "v2ta-trablon:2": ("Phlebotomy services are not managed", "administrative_field"),
    "v2ta-hbscreen:44": ("Suggested citation for this article:", "publication_note"),
}


def project_table(e, table):
    # This source uses a different physical cell count on rows with rowspan.
    # The textual and DOM views must be projected together. Never split a value on a bar.
    labels = [c["text"] for c in table[0]]
    require(
        len(e.lines) == len(table)
        and all("|" not in c["text"] and c["cols"] == 1 for r in table for c in r),
        e.id,
    )
    out = []
    for line, r, (slots, _) in zip(e.lines, table, columns(table)):
        raw = line.group()
        require(raw == html_text(r), (e.id, "table mismatch"))
        bars = [x.start() for x in re.finditer(r"\|", raw)]
        require(len(bars) + 1 == len(r), e.id)
        keep = [i for i, j in enumerate(slots) if labels[j] not in ADMIN]
        require(keep and keep[0] == 0, "Unexpected leading administrative column")
        filtered = [r[i] for i in keep]
        out.append(filtered)
        for i, j in zip(keep, keep[1:] + [len(r)]):
            if j == i + 1:
                continue
            a = bars[i]
            b = bars[j - 1] if j < len(r) else len(raw)
            if j == len(r):
                a = len(raw[:a].rstrip())
            e.cut(line.start() + a, line.start() + b, "administrative_field")
    require(e.slice()[0] == "\n".join(html_text(r) for r in out), "Invalid table field offsets")
    e.m["tables"] = [out]


def website(e):
    m = e.m
    g = m["collection"]
    if g == "medlineplus":
        for line in e.lines:
            if MED_NAV.fullmatch(line.group()):
                e.drop(line, "navigation")
        return
    if e.id == "v2cn-jning:1":
        project_table(e, m["tables"][0])
        return
    if g == "international_web":
        if m["heading"] in PURE and not m.get("tables"):
            e.mark(
                "bibliography"
                if "References" in m["heading"] or m["heading"] == "Citations"
                else "directory_or_credit"
            )
            return
        if e.id in {"v2ta-trablon:3", "v2ta-trabnhs:8", "add-tg-nhs:11"}:
            e.mark("administrative_only")
            return
        if e.id == "v2ta-hbscreen:44":
            # A References section ALSO contains two clinical tables and five boxes.
            anchor = e.text.index("Return to your place in the text BOX 1.")
            require(len(m["tables"]) == 2, "Changed mixed references layout")
            e.cut(0, anchor, "bibliography")
            e.m["original_heading"] = m["heading"]
            e.m["heading"] = m["title"]
            e.role = "mixed_tables_and_notes"
        if e.id == "v2ta-trablon:2":
            e.cut(0, e.text.index("Different tests have different sample"), "administrative_field")
            e.role = "specimen_guidance"
    end = len(e.text)
    if e.id in TAIL:
        marker, reason = TAIL[e.id]
        end = next(x.start() for x in e.lines if x.group().startswith(marker))
        e.cut(end, len(e.text), reason)
    for line in e.lines:
        if line.start() >= end:
            break
        s = line.group()
        if g == "china_web":
            if BYLINE.match(s):
                e.drop(line, "byline")
            elif CONTACT.match(s):
                e.drop(line, "contact_note")
            elif e.id == "v2cn-cd-cbc:1" and s in {"|", "2023年11月24日"}:
                e.drop(line, "layout")
                e.m["tables"] = []
            elif e.id == "v2cn-jt-ca:1" and "新华医院 普外科" in s and len(s) < 30:
                e.drop(line, "byline")
            else:
                for mat in re.finditer(r"（(?:图片来自网络|文字来源：[^）]+)）", s):
                    e.cut(line.start() + mat.start(), line.start() + mat.end(), "byline")
        elif NAV.fullmatch(s):
            e.drop(line, "navigation")
        elif s.startswith("Return to your place in the text "):
            e.cut(line.start(), line.start() + len("Return to your place in the text "), "navigation")
        elif e.id == "v2ta-hbscreen:43" and s.startswith("All authors have completed"):
            e.drop(line, "publication_note")
            e.m["original_heading"] = m["heading"]
            e.m["heading"] = m["title"]
        elif s.startswith("For a downloadable booklet about"):
            e.drop(line, "navigation")
        elif e.id == "v2ta-trablon:1" and s in ("Turnaround time", "21 days"):
            e.drop(line, "administrative_field")
        elif e.id in ("v2ta-hbscreen:44", "v2ta-hbcohort:22") and re.match(r"^[*†§\s]*Source:", s):
            e.drop(line, "source_note")
