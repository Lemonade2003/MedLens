"""Tiny lexical fixtures for CI. Never save these as the real medical dictionary."""

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from medlens.retrieval import scope, terms
from medlens.retrieval.tokenizer import SYNONYMS


def lexical_fixture(cls):
    if (SYNONYMS / "concepts.jsonl").is_file():
        return SYNONYMS
    folder = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
    markers = [
        "癌胚抗原",
        "直接胆红素",
        "间接胆红素",
        "总胆红素",
        "尿微量白蛋白",
        "低密度脂蛋白胆固醇",
        "高密度脂蛋白胆固醇",
        "白细胞计数",
        "β2-微球蛋白",
        "超敏C反应蛋白",
        "网织红细胞百分比",
        "25-羟基维生素D",
        "糖类抗原19-9",
        "D-二聚体",
        "HPV16型DNA",
        "糖化血红蛋白",
        "血色素",
    ]
    items = [
        {
            "concept_id": str(i),
            "canonical_name_zh": m,
            "canonical_name_en": "",
            "query_scope": "standard_candidate",
        }
        for i, m in enumerate(markers)
    ]
    aliases = [
        {
            "concept_id": "0",
            "alias": m,
            "term_key": terms._key(m),
            "direction": "expand_only",
            "relation": "query",
            "can_expand": True,
            "type": "zh" if m == markers[0] else "abbr",
        }
        for m in ("CEA", markers[0])
    ]
    aliases.extend(
        {
            "alias": name,
            "type": "abbr",
            "term_key": terms._key(name),
            "concept_id": "disabled",
            "can_expand": False,
        }
        for name in ("NEUT#", "NEUT%", "LDL-C", "A/G")
    )
    for name, data in (("concepts", items), ("aliases", aliases)):
        (folder / f"{name}.jsonl").write_text(
            "".join(json.dumps(x) + "\n" for x in data), encoding="utf8"
        )
    (folder / "ambiguous_terms.csv").write_text("term_key\n白蛋白\n", encoding="utf8")
    return folder


def local_queries(cls):
    if not scope.CHUNKS.is_file():
        rows = [
            {"metadata": {"collection": c, "source_id": sid, "organization": org, "language": lang}}
            for c, sid, org, lang in [
                ("china_pdf", "cn-qd8", "青岛市第八人民医院", "zh"),
                ("medlineplus", "mp-demo", "MedlinePlus", "en"),
            ]
        ]
        scope._catalog.cache_clear()
        cls.addClassCleanup(scope._catalog.cache_clear)
        cls.enterClassContext(patch.object(scope, "jsonl", return_value=rows))
    if not (SYNONYMS / "concepts.jsonl").is_file():
        terms._index.cache_clear()
        cls.addClassCleanup(terms._index.cache_clear)
        cls.enterClassContext(patch.object(terms, "SYNONYMS", lexical_fixture(cls)))
