"""Render a self-contained local browser. Escape embedded JSON and never embed raw HTML."""

from pathlib import Path

from .base import NAMES, encode, require


def html(summary, rows, issues):
    groups = {g: summary["collections"][g] for g in NAMES}
    payload = {k: v for k, v in summary.items() if not k.endswith("sha256") and k != "collections"}
    payload.update(groups=groups, order=list(NAMES), issues=issues, rows=rows)
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    require(template.count("__PAYLOAD__") == 1, "viewer data slot")
    return template.replace("__PAYLOAD__", encode(payload).replace("<", r"\u003c"))
