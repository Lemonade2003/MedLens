"""Keep physical table rows together and preserve their positions in the loaded text."""

import re

from medlens.loading.base import clean, require

from .text import Part


def html_text(row):
    return clean(" | ".join(cell["text"] for cell in row))


def html_spans(body, tables):
    """Use the loader's original textual rendering. Never guess positions by splitting on '|'."""
    cursor = 0
    for i, table in enumerate(tables, 1):
        # A layout-only (image) table contains no recoverable text.
        if not any(c["text"] for r in table for c in r):
            continue
        lines = [html_text(r) for r in table]
        rendered = "\n".join(line for line in lines if line)
        start = body.find(rendered, cursor)
        require(start >= cursor, ("Cannot locate HTML table", i))
        cursor = start + len(rendered)
        yield i, start, cursor, lines, table


def columns(table):
    """Map each *present* cell to its original column, without filling absent values."""
    reserved = {}
    for num, row in enumerate(table, 1):
        inherited = {str(k + 1): v[0] for k, v in reserved.items() if v[1] >= num}
        pos = 0
        current = []
        for cell in row:
            while reserved.get(pos, (0, 0))[1] >= num:
                pos += 1
            width = max(cell["cols"], 1)
            current.append(pos)
            for i in range(pos, pos + width):
                require(reserved.get(i, (0, 0))[1] < num, ("overlapping merged cells", num))
                if cell["rows"] > 1:
                    reserved[i] = (num, num + cell["rows"] - 1)
            pos += width
        yield current, inherited


def line_ranges(body, start, end):
    runs = []
    for match in re.finditer(r"[^\n]+", body[start:end]):
        runs.append((start + match.start(), start + match.end()))
    return runs


def pack(budget, body, head, units, mode, *, table=None, context=""):
    """Pack complete consecutive rows. units are (start, end, first_row, last_row)."""
    begin = None
    stop = lo = hi = 0

    def result(left, right, first, last):
        return Part(
            left, right, mode, context, {"row_start": first, "row_end": last, "table_number": table}
        )

    header = head + ("\n" + context if context else "")
    for left, right, a, b in units:
        if begin is not None and not budget.fits(header, body[begin:right]):
            yield result(begin, stop, lo, hi)
            begin = None
        if begin is None:
            require(budget.fits(header, body[left:right]), ("Oversized indivisible grid row", a))
            begin, lo = left, a
        stop, hi = right, b
    if begin is not None:
        yield result(begin, stop, lo, hi)


def pdf_grid(budget, body, head, table):
    rows = line_ranges(body, 0, len(body))
    units = []
    for i, (left, right) in enumerate(rows, 1):
        # A continuation with blank leading cells should stay next to its
        # preceding row if it fits. This changes the window, never the cell values.
        if (
            units
            and body[left:right].lstrip().startswith("|")
            and budget.fits(head, body[units[-1][0] : right])
        ):
            units[-1] = (units[-1][0], right, units[-1][2], i)
        else:
            units.append((left, right, i, i))
    yield from pack(budget, body, head, units, "pdf_grid", table=table)


def pdf_fields(budget, body, head):
    # Prefer an entire field over an isolated trailing method or footnote.
    fields = line_ranges(body, 0, len(body))
    cuts = [
        (abs(budget.size(body[:a]) - budget.size(body[a:])), i, a)
        for i, (a, _) in enumerate(fields[1:], 1)
        if budget.fits(head, body[:a]) and budget.fits(head, body[a:])
    ]
    if cuts:
        _, i, a = min(cuts)
        yield Part(0, a, "pdf_fields", info={"field_start": 1, "field_end": i})
        yield Part(a, len(body), "pdf_fields", info={"field_start": i + 1, "field_end": len(fields)})
        return
    parts = list(_long_fields(budget, body, head))
    glued = []
    for item in parts:
        if glued and (item.mode == "pdf_fields" or glued[-1].mode == "pdf_fields"):
            before = glued[-1]
            h = head + ("\n" + before.context if before.context else "")
            if budget.fits(h, body[before.start : item.end]):
                before.end = item.end
                before.mode = "pdf_field_text"
                before.info["field_end"] = item.info["field_end"]
                continue
        glued.append(item)
    yield from glued


def _long_fields(budget, body, head):
    """For a single oversized PDF row, keep the named fields as atomic as possible."""
    pending = []
    for i, (left, right) in enumerate(line_ranges(body, 0, len(body)), 1):
        field = body[left:right]
        if budget.fits(head, field):
            pending.append((left, right, i, i))
            continue
        if pending:
            yield from pack_fields(budget, body, head, pending)
            pending = []
        label, sep, _ = field.partition("\u3000")
        extra = label if sep else ""
        header = head + ("\n" + extra if extra else "")
        for item in budget.prose(body, header, left, right, mode="pdf_field_text", context=extra):
            item.info.update(field_start=i, field_end=i)
            if item.start == left:
                item.context = ""
            yield item
    if pending:
        yield from pack_fields(budget, body, head, pending)


def pack_fields(budget, body, head, fields):
    for p in pack(budget, body, head, fields, "pdf_fields"):
        p.info = {"field_start": p.info["row_start"], "field_end": p.info["row_end"]}
        yield p


def table_parts(budget, body, head, span):
    num, left, right, lines, table = span
    rows = line_ranges(body, left, right)
    require(len(rows) == len(table), ("Blank HTML row", num))
    labels = [c["text"] for c in table[0]]
    is_catalog = bool(set(labels) & {"项目名称", "项目组合", "中文名称"})
    if is_catalog:
        # A row with an age band can belong to a multi-row item. Preserve the group
        # declared by the original rowspan, without inferring missing clinical values.
        key = next(j for j, x in enumerate(labels) if x in ("项目名称", "中文名称"))
        groups = {}
        for n, (present, shared) in enumerate(columns(table), 1):
            if n == 1:
                continue
            names = [labels[j] if j < len(labels) else "" for j in present]
            require(all(names), ("Unmapped column", num, n))
            owner = shared.get("1", n) if labels[0] == "序号" else shared.get(str(key + 1), n)
            groups.setdefault(owner, []).append({"row": n, "columns": names, "shared_from": shared})
        for owner, layout in groups.items():
            last = layout[-1]["row"]
            require(
                owner == layout[0]["row"] and last - owner + 1 == len(layout),
                ("Noncontiguous item", num, owner),
            )
            a = left if owner == 2 else rows[owner - 1][0]
            b = rows[last - 1][1]
            notes = []
            if owner != 2:
                notes.append("列名 · " + " | ".join(layout[0]["columns"]))
            for cur, previous in zip(layout[1:], layout):
                if cur["columns"] != previous["columns"]:
                    notes.append(f"第 {cur['row']} 行起 · " + " | ".join(cur["columns"]))
            context = "\n".join(notes)
            meta = {
                "table_number": num,
                "row_start": owner,
                "row_end": last,
                "row_layout": layout,
                "header_row": 1,
                "includes_header": owner == 2,
            }
            named = any(
                cell["text"]
                for entry in layout
                for name, cell in zip(entry["columns"], table[entry["row"] - 1])
                if name in ("项目名称", "中文名称", "英文名称", "项目组合")
            )
            if not named:
                meta["needs_source_context"] = True
            yield Part(a, b, "html_item" if named else "html_fragment", context, meta)
        return
    # Keep a small comparison table intact. For the tests/options table the full-width
    # label is meaningful only together with its following advantages/disadvantages.
    if budget.fits(head, body[left:right]):
        yield Part(
            left, right, "html_table", info={"table_number": num, "row_start": 1, "row_end": len(rows)}
        )
        return
    units = []
    for n, (a, b) in enumerate(rows, 1):
        if n > 1 and len(table[n - 2]) == 1 and table[n - 2][0]["cols"] > 1:
            prev = units.pop()
            units.append((prev[0], b, prev[2], n))
        else:
            units.append((a, b, n, n))
    if all(c["header"] for c in table[0]):
        context = lines[0]
        if len(units) > 1:
            units = [(left, units[1][1], 1, units[1][3]), *units[2:]]
    else:
        context = ""
    for part in pack(budget, body, head, units, "html_table", table=num, context=context):
        if part.start == left:
            part.context = ""
        yield part


def web_page(budget, body, head, tables):
    cursor = 0
    for span in html_spans(body, tables):
        _, left, right, _, _ = span
        yield from budget.prose(body, head, cursor, left, mode="web_text")
        yield from table_parts(budget, body, head, span)
        cursor = right
    yield from budget.prose(body, head, cursor, len(body), mode="web_text")
