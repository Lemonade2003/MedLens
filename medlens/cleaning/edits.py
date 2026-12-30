"""Deletion-only edits. Offsets are Python character offsets [start, end) into the loaded parent."""

import re
from collections import Counter

from medlens.loading.base import require


class Edits:
    def __init__(self, doc):
        self.id = doc.id
        self.text = doc.page_content
        self.m = doc.metadata.copy()
        self.intervals = []
        self.reasons = Counter()
        self.decision = None
        self.role = doc.metadata["kind"]
        self.lines = list(re.finditer("[^\n]+", self.text))

    def mark(self, reason, status="exclude"):
        self.decision = status
        self.reasons[reason] += 1

    def cut(self, a, b, reason):
        require(0 <= a < b <= len(self.text), (self.id, a, b))
        self.intervals.append((a, b))
        self.reasons[reason] += 1

    def drop(self, line, reason):
        a, b = line.span()
        if self.text[b : b + 1] == "\n":
            b += 1
        self.cut(a, b, reason)

    def slice(self):
        # Keep substrings verbatim. Every surviving character has one source position.
        source = 0
        spans = []
        for a, b in sorted(self.intervals):
            if a > source:
                spans.append([source, a])
            source = max(source, b)
        if source < len(self.text):
            spans.append([source, len(self.text)])
        while spans:
            a, b = spans[0]
            trimmed = self.text[a:b].lstrip()
            if trimmed:
                spans[0][0] = b - len(trimmed)
                break
            spans.pop(0)
        while spans:
            a, b = spans[-1]
            trimmed = self.text[a:b].rstrip()
            if trimmed:
                spans[-1][1] = a + len(trimmed)
                break
            spans.pop()
        return "".join(self.text[a:b] for a, b in spans), spans


def to_source(spans, lo, hi):
    """Return raw document intervals for a clean chunk, excluding synthetic headers."""
    out = []
    base = 0
    for a, b in spans:
        end = base + b - a
        left, right = max(lo, base), min(hi, end)
        if left < right:
            out.append([a + left - base, a + right - base])
        if end >= hi:
            break
        base = end
    require(sum(b - a for a, b in out) == hi - lo, "Missing source interval")
    return out
