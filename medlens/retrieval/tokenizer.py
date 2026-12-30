"""One lexical analyzer for both BM25 documents and queries. Dense encoding stays separate."""

import json
import re
import unicodedata
from pathlib import Path

import jieba

ROOT = Path(__file__).resolve().parents[2]
SYNONYMS = ROOT / "data/terminology/synonyms"
_HAN = re.compile(r"[\u3400-\u9fff]+")
_WORDS = re.compile(r"[\u3400-\u9fff]+|[a-zα-ω][a-zα-ω0-9]*|\d+(?:\.\d+)?|(?<=\d)%|[↑↓±]|\([+-]{1,4}\)")
_DASHES = str.maketrans("‐‑‒–−﹣", "------")
# Keep single characters, negation, result directions and specimen words unless explicitly listed.
_STOP = {
    "的",
    "了",
    "我",
    "我的",
    "是",
    "吗",
    "呢",
    "啊",
    "和",
    "与",
    "及",
    "或",
    "在",
    "有",
    "什么",
    "请问",
    "一下",
    "但是",
}
_STOP |= {
    "an",
    "the",
    "is",
    "are",
    "of",
    "for",
    "and",
    "or",
    "to",
    "in",
    "on",
    "my",
    "what",
    "does",
    "do",
}
# These occur in the manuals but are not always present as stand-alone abbreviations.
_SPECIAL = {
    "β2-mg",
    "25(oh)d",
    "1,25(oh)2d",
    "25-羟基维生素d",
    "hs-crp",
    "ret%",
    "d-di",
    "d-dimer",
    "alt/ast",
    "pt/inr",
    "s/co",
    "na+",
    "k+",
    "ca2+",
    "cl-",
    "hco3-",
    "ca19-9",
    "ca15-3",
    "ca72-4",
    "糖类抗原19-9",
    "糖类抗原15-3",
    "糖类抗原72-4",
}
_DIRECTIONS = {
    "偏高",
    "偏低",
    "升高",
    "降低",
    "增高",
    "下降",
    "阳性",
    "阴性",
    "弱阳性",
    "未检出",
    "检出",
    "正常",
    "异常",
}
# Keep numbers and units separate, including in '6.11mmol/L'. Do not join arbitrary slashes.
_UNIT = re.compile(
    r"(?<![a-zα-ω])(?:10\^(?:6|9|12)|[mμunpfk]?(?:mol|g|iu|u|eq)|copies)"
    r"[ \t]*/[ \t]*(?:[dmμu]?l|kg|24h)(?![a-zα-ω0-9])"
)


def _normalize(text: str) -> str:
    text = text.replace("10⁹/", "10^9/").replace("10¹²/", "10^12/").replace("10⁶/", "10^6/")
    text = unicodedata.normalize("NFKC", text).translate(_DASHES).casefold()
    text = re.sub(r"(?<![a-z0-9])ca[ \t]*(19|15|72)[ \t]*-[ \t]*(9|3|4)(?!\d)", r"ca\1-\2", text)
    text = re.sub(r"(?<![a-z0-9])ca[ \t]+(125|199|153|724)(?!\d)", r"ca\1", text)
    return re.sub(r"(?<![a-z0-9])c[ \t]+反应蛋白", "c反应蛋白", text)


def _records(path):
    with path.open(encoding="utf-8-sig") as rows:
        for line in rows:
            if line.strip():
                yield json.loads(line)


def _lexicon(folder):
    names = {
        _normalize(row["canonical_name_zh"].strip())
        for row in _records(folder / "concepts.jsonl")
        if row["query_scope"] == "standard_candidate"
    }
    if not names:
        raise ValueError("No standard candidate terms in concepts.jsonl")
    protected = _SPECIAL.copy()
    for row in _records(folder / "aliases.jsonl"):
        term = _normalize(row["alias"].strip())
        # Boundary protection never creates an expansion, even for ambiguous abbreviations.
        if row["type"] == "abbr" and re.search(r"[^a-z0-9]", term):
            protected.add(term)
        # Keep a heading such as 白细胞计数(WBC) searchable by both tokens.
        elif (
            row["type"] == "zh"
            and row["can_expand"] is True
            and not re.search(r"[()\[\]]|[\u3400-\u9fff][a-z]{3,}$", term)
        ):
            names.add(term)
    han = {t for t in names if len(t) > 1 and _HAN.fullmatch(t)}
    protected.update(
        t for t in names if _HAN.search(t) and not _HAN.fullmatch(t) and not re.search(r"[\s、;]", t)
    )
    return han, protected


def _matcher(terms):
    # Longer special forms must win, e.g. hs-CRP before CRP. Boundaries allow adjacent Han text.
    groups = {}
    for term in sorted(terms, key=lambda s: (-len(s), s)):
        if term:
            left = "" if _HAN.match(term) else r"(?<![a-zα-ω0-9])"
            right = "" if _HAN.match(term[-1]) else r"(?![a-zα-ω0-9])"
            groups.setdefault(left, []).append(re.escape(term) + right)
    parts = [f"(?P<unit>{_UNIT.pattern})"]
    for left, literals in groups.items():
        parts.append(left + "(?:" + "|".join(literals) + ")")
    return re.compile("|".join(parts))


class MedicalTokenizer:
    """Reuse one instance. Output is case-folded, ordered and retains term frequency."""

    def __init__(self, synonyms: Path = SYNONYMS):
        self.terms, protected = _lexicon(Path(synonyms))
        self._protected = _matcher(protected)
        self._jieba = jieba.Tokenizer()
        # Use a private dictionary, without mutating jieba.dt or a global user dictionary.
        self._jieba.tmp_dir = str(ROOT / ".tmp")
        Path(self._jieba.tmp_dir).mkdir(exist_ok=True)
        self._jieba.initialize()
        for term in sorted(self.terms.union(_DIRECTIONS), key=lambda s: (len(s), s)):
            self._jieba.add_word(term)

    def _plain(self, text):
        for match in _WORDS.finditer(text):
            word = match[0]
            if _HAN.fullmatch(word):
                yield from self._jieba.cut(word, cut_all=False)
            else:
                yield word

    def tokenize(self, text: str) -> list[str]:
        text = _normalize(text)
        result = []
        start = 0
        for match in self._protected.finditer(text):
            result.extend(self._plain(text[start : match.start()]))
            token = match[0]
            if match.lastgroup == "unit":
                token = re.sub(r"\s+", "", token)
                token = re.sub(r"^u(?=mol/|g/)", "μ", token)
            result.append(token)
            start = match.end()
        result.extend(self._plain(text[start:]))
        return [word for word in result if word not in _STOP]

    __call__ = tokenize
