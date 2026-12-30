"""Load physical PDF rows with page geometry and conservative cross-page links."""

import re

import pdfplumber
import pymupdf

from .base import SourceLoader, clean, require


def keep_grid(stem, shape, box):
    # Repeated document-control tables (approval, version) are page furniture.
    return shape[1] >= 3 and not (
        stem.startswith("bd-") and box[1] < 70 or stem == "shaoxing" and box[1] < 110
    )


def headers(stem, raw):
    width = len(raw[0])
    first = raw[0]
    if stem == "sysu7":
        return [
            "项目组合",
            "测定项目（缩写）",
            "正常参考范围（单位）",
            "临床意义",
            "样本类型",
            "检测方法学",
            "出报告时间",
        ], 2 if "中山大学" in first[0] else 1
    if stem.startswith("bd-"):
        skip = int("项目名称" in "".join(first) and "临床意义" in "".join(first))
        if stem == "bd-endo" and width == 7:
            return [
                "序号",
                "项目名称",
                "生物参考区间",
                "可报告区间",
                "单位",
                "检测方法",
                "临床意义",
            ], skip
        if stem == "bd-lab":
            if width == 7:
                return [
                    "组合/分类",
                    "项目名称",
                    "生物参考区间",
                    "可报告区间",
                    "单位",
                    "检测方法",
                    "临床意义",
                ], skip
            if width == 6:
                return ["项目名称", "生物参考区间", "可报告区间", "单位", "检测方法", "临床意义"], skip
            if width == 5:
                return ["项目名称", "生物参考区间", "单位", "检测方法", "临床意义"], skip
        return [], skip
    if stem == "shaoxing" and "项目名称" not in "".join(first):
        return [], 0
    if stem == "qd8" and not re.search("项目|名称|部门|序号|类别", "".join(first)):
        return [], 0
    return [re.sub(r"\s+", "", s) for s in first], 1


def row_links(table, raw):
    """A null cell is not a clinical fact. Link to the physical owner only within its box."""
    owners = {}
    for i, row in enumerate(table.rows):
        for j, cell in enumerate(row.cells):
            if not cell or not raw[i][j]:
                continue
            _x0, y0, _x1, y1 = cell
            for n in range(i + 1, len(table.rows)):
                r = table.rows[n]
                if r.bbox[1] >= y1 - 1:
                    break
                if r.cells[j] is None and r.bbox[1] > y0 + 1:
                    owners[n, j] = i
    return owners


def number_box(box):
    return [round(z, 2) for z in box] if box else None


def narrative(page, stem, grids):
    # Exclude table interiors from running text, but keep notes above / below each grid.
    blocks = []
    for b in page.get_text("blocks", sort=True):
        if b[6] != 0:
            continue
        rect = pymupdf.Rect(b[:4])
        if any(
            rect.get_area() and (rect & pymupdf.Rect(t.bbox)).get_area() > 0.5 * rect.get_area()
            for t in grids
        ):
            continue
        s = clean(b[4])
        if not s:
            continue
        if stem.startswith("bd-") and (b[3] < 95 or b[1] > page.rect.height - 55) and grids:
            continue
        if stem == "shaoxing" and b[3] < 116:
            continue
        if re.fullmatch(r"[\d /]+|第\s*\d+\s*页.*|WS/T\s*662[—-]2020", s):
            continue
        if "批准人" in s or "编制人" in s or "BDYZX-" in s:
            continue
        blocks.append(s)
    return "\n".join(blocks)


class ManualLoader(SourceLoader):
    def lazy_load(self):
        for r in self.inv.groups["china_pdf"]:
            yield from self.manual(r)

    def manual(self, r):
        src = self.root / r["path"]
        stem = src.stem
        prev = None
        with pymupdf.open(src) as pdf, pdfplumber.open(src) as audit:
            require(len(pdf) == len(audit.pages), stem)
            for i, page in enumerate(pdf, 1):
                text = page.get_text().strip()
                loc = f"第 {i} 页"
                record = {
                    "file": r["path"],
                    "page": i,
                    "text_chars": len(text),
                    "source_id": r["doc_id"],
                }
                self.inv.pages.append(record)
                if not text:
                    empty = not (page.get_images() or page.get_drawings())
                    reason = "blank_page" if empty else "requires_ocr"
                    record.update(status=reason, documents=0)
                    self.inv.issue(r["doc_id"], loc, reason)
                    prev = None
                    continue
                # Preserve page text for inspection even when no row can be labeled.
                record["text"] = text
                candidate = page.find_tables()
                grids = [
                    t for t in candidate.tables if keep_grid(stem, (t.row_count, t.col_count), t.bbox)
                ]
                shape = [(t.row_count, t.col_count) for t in grids]
                check = audit.pages[i - 1]
                alt = [
                    (len(t.rows), len(t.rows[0].cells))
                    for t in check.find_tables()
                    if keep_grid(stem, (len(t.rows), len(t.rows[0].cells)), t.bbox)
                ]
                check.close()
                flags = [] if shape == alt else ["grid_disagreement"]
                if flags:
                    self.inv.issue(r["doc_id"], loc, flags[0])
                count = 0
                for j, table in enumerate(grids, 1):
                    raw = [[clean(x) for x in line] for line in table.extract()]
                    table_loc = f"{loc} · 表 {j}"
                    tid = f"{r['doc_id']}:p{i}t{j}"
                    keys, skip = headers(stem, raw)
                    if len(keys) != table.col_count or len(raw) <= skip:
                        keys = []
                    links = row_links(table, raw)
                    self.inv.pdf_tables.append(
                        {
                            "id": tid,
                            "source_id": r["doc_id"],
                            "page": i,
                            "table": j,
                            "bbox": number_box(table.bbox),
                            "headers": keys,
                            "header_rows": skip,
                            "rows": raw,
                            "cells": [[number_box(b) for b in row.cells] for row in table.rows],
                        }
                    )
                    if not keys:
                        self.inv.issue(r["doc_id"], table_loc, "complex_table")
                        body = "\n".join(" | ".join(line) for line in raw)
                        if body.strip(" |\n"):
                            yield self.document(
                                r,
                                f"p{i}t{j}",
                                body,
                                heading="复杂表格 · 保留原网格",
                                kind="grid",
                                locator=table_loc,
                                parser="PyMuPDF · grid",
                                table_id=tid,
                                page=i,
                                table=j,
                                bbox=number_box(table.bbox),
                                flags=flags + ["complex_table"],
                            )
                            count += 1
                        prev = None
                        continue
                    col = next((a for a, h in enumerate(keys) if "测定项目" in h or "项目名称" in h), 0)
                    for m, values in enumerate(raw[skip:], skip):
                        if not any(values):
                            continue
                        key = f"p{i}t{j}r{m + 1}"
                        name = values[col]
                        if "包含项目" in keys:
                            name = values[keys.index("包含项目")] or name
                        reasons = list(flags)
                        refs = {}
                        own = table.rows[m]
                        for n in range(len(keys)):
                            if (m, n) in links:
                                refs[str(n + 1)] = links[m, n] + 1
                        # Preserve shared information as a pointer; never fabricate a new value.
                        if refs:
                            reasons.append("shared_cell")
                        if m in links.values():
                            reasons.append("shared_owner")
                        previous = None
                        if not name:
                            reasons.append("missing_name")
                            if prev and prev[0] == i - 1 and m == skip and j == 1 and prev[2] == keys:
                                previous = prev[1]
                                reasons.append("possible_continuation")
                        if stem == "qd8" and "临床意义" not in "".join(keys):
                            reasons.append("catalog_only")
                        if stem == "bd-lab" and col == 1 and not name and values[0]:
                            name = values[0]
                        if "临床意义" in "".join(keys) and not any(
                            v for h, v in zip(keys, values) if "临床意义" in h
                        ):
                            reasons.append("no_local_interpretation")
                        body = "\n".join(
                            f"{h or '列' + str(n + 1)}　{v}"
                            for n, (h, v) in enumerate(zip(keys, values))
                            if v
                        )
                        yield self.document(
                            r,
                            key,
                            body,
                            heading=name or "未独立标名的表格行",
                            kind="table_row",
                            locator=f"{table_loc} · 行 {m + 1}",
                            parser="PyMuPDF · row",
                            page=i,
                            table=j,
                            row=m + 1,
                            table_id=tid,
                            headers=keys,
                            values=values,
                            bbox=number_box(own.bbox),
                            shared_from=refs,
                            previous_candidate=previous,
                            flags=reasons,
                        )
                        count += 1
                        prev = (i, f"{r['doc_id']}:{key}", keys)
                notes = narrative(page, stem, grids)
                if not grids:
                    prev = None
                if not count and not notes:
                    notes = text
                if notes:
                    note_flags = list(flags)
                    if grids and len(notes) < 30:
                        note_flags.append("caption")
                    if (
                        (stem == "bd-endo" and i < 3)
                        or (stem == "bd-lab" and i == 1)
                        or (stem == "qd8" and i < 5)
                        or (stem == "nhc-va" and i < 3)
                    ):
                        note_flags.append("front_matter")
                    yield self.document(
                        r,
                        f"p{i}",
                        notes,
                        heading=loc + (" · 表外文字" if grids else " · 页正文"),
                        kind="page",
                        locator=loc,
                        parser="PyMuPDF · text",
                        page=i,
                        flags=note_flags,
                    )
                    count += 1
                record.update(
                    status="loaded",
                    documents=count,
                    geometry=shape,
                    secondary=alt,
                    disagreement=shape != alt,
                )
