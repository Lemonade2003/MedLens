"""Token budgets, exact source offsets and bounded context for natural text."""

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from tokenizers import Tokenizer

from medlens.loading.base import ROOT, checksum, require

TOKENIZER = ROOT / "models" / "bge-m3" / "tokenizer.json"
DIGEST = "21106b6d7dab2952c1d496fb21d5dc9db75c28ed361a05f5020bbba27810dd08"
LIMIT = 512
OVERLAP = 48
# Capturing groups are reserved by the LangChain splitter. Avoid decimals and abbreviations.
SEPARATORS = [
    r"\n{2,}",
    r"\n",
    r'[。！？!?]+[”」’"]*|(?<!\b[A-Z])(?<!\bDr)(?<!\bMr)(?<!\bvs)\.(?=\s|$)',
    r"[；;]",
    r"，|,(?!\d)",
    r"\s+",
    "",
]


@dataclass
class Part:
    start: int
    end: int
    mode: str
    context: str = ""
    info: dict = field(default_factory=dict)


def prefix(m):
    return "\n".join(dict.fromkeys(v.strip() for v in (m["title"], m["heading"]) if v and v.strip()))


def join(header, raw):
    return header + "\n\n" + raw.strip() if header else raw.strip()


class Budget:
    def __init__(self, path=TOKENIZER):
        path = Path(path)
        require(path.is_file(), f"Missing BGE-M3 tokenizer: {path}")
        require(checksum(path) == DIGEST, "Unexpected BGE-M3 tokenizer checksum")
        self.encoder = Tokenizer.from_file(str(path))
        self.encoder.no_truncation()
        self.encoder.no_padding()
        self.special = self.encoder.num_special_tokens_to_add(False)
        self.size = lru_cache(8192)(self._size)

    def _size(self, text):
        return len(self.encoder.encode(text, add_special_tokens=False).ids)

    def count(self, text):
        return self.size(text) + self.special

    def fits(self, header, body):
        return self.count(join(header, body)) <= LIMIT

    def _ranges(self, text, header):
        """Let LangChain decide the natural boundaries. Apply overlap separately for exact offsets."""
        available = LIMIT - self.count(header) - 4
        require(available > OVERLAP + 20, "Header too long for splitting")
        # Reserve enough room for a 48-token context window after the first chunk.
        splitter = RecursiveCharacterTextSplitter(
            length_function=self.size,
            separators=SEPARATORS,
            is_separator_regex=True,
            keep_separator="end",
            strip_whitespace=False,
            chunk_size=available - OVERLAP,
            chunk_overlap=0,
        )
        pieces = splitter.split_text(text)
        require("".join(pieces) == text, "Lossy recursive split")
        bounds = [0]
        for part in pieces:
            bounds.append(bounds[-1] + len(part))
        # Compact adjacent fragments that fit without cutting a paragraph.
        start = 0
        for i, end in enumerate(bounds[1:], 1):
            if not self.fits(header, text[start:end]):
                prev = bounds[i - 1]
                if start < prev and text[start:prev].strip():
                    yield start, prev
                    start = prev
                # Non-additive tokenization can exceed the estimate even for a single piece.
                while not self.fits(header, text[start:end]):
                    tail = self.encoder.encode(text[start:end], add_special_tokens=False)
                    cut = start + tail.offsets[available - OVERLAP][0]
                    require(
                        start < cut < end and self.fits(header, text[start:cut]),
                        "Cannot split oversized token",
                    )
                    yield start, cut
                    start = cut
        if start < len(text):
            yield start, len(text)

    def _suffix(self, text, first, boundary, end, header):
        # Overlap only within this unit, at a word or sentence boundary, never across rows.
        prev = text[first:boundary]
        tokens = self.encoder.encode(prev, add_special_tokens=False)
        if len(tokens.ids) < 2:
            return boundary
        target = tokens.offsets[max(1, len(tokens.ids) - OVERLAP)][0]
        fragment = prev[target:]
        # Prefer a complete previous sentence. Fall back to the nearest word / CJK boundary.
        candidates = [target + x.end() for x in re.finditer(r"[。！？!?；;]\s*|\.\s+|\n+", fragment)]
        natural = [n for n in candidates if self.size(prev[n:]) >= 16]
        words = [target + x.start() for x in re.finditer(r"(?<=\s)\S|[\u3400-\u9fff]", fragment)]
        for offset in dict.fromkeys(natural + words):
            if (
                offset > 0
                and self.size(prev[offset:]) <= OVERLAP
                and self.fits(header, text[first + offset : end])
            ):
                return first + offset
        return boundary

    def prose(self, body, header, left=0, right=None, *, mode="recursive", context=""):
        if right is None:
            right = len(body)
        text = body[left:right]
        if not text.strip():
            return
        if self.fits(header, text):
            yield Part(left, right, mode, context)
            return
        previous = None
        for start, end in self._ranges(text, header):
            if not text[start:end].strip():
                continue
            pos = start if previous is None else self._suffix(text, previous, start, end, header)
            yield Part(left + pos, left + end, mode, context)
            previous = start
