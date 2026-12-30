"""Question-bound metadata constraints, independent of any LLM or retrieval engine."""

import unittest
from unittest.mock import patch

from medlens.retrieval import scope
from medlens.retrieval.scope import ScopeError, resolve_filters


def _row(sid, collection, organization, language):
    return {
        "metadata": {
            "source_id": sid,
            "collection": collection,
            "organization": organization,
            "language": language,
        }
    }


class ScopeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = [
            _row("mp-alt-blood-test", "medlineplus", "MedlinePlus, National Library of Medicine", "en"),
            _row("h3-alt", "health3", "Health3-app/biomarker-extensions", "en"),
            _row("v2ta-hpv", "international_web", "Centers for Disease Control and Prevention", "en"),
            _row("v2ta-cmv", "international_web", "Centers for Disease Control and Prevention", "en"),
            _row("ai-123", "ai_curated", "MedlinePlus", "zh"),
            _row("cn-qd8", "china_pdf", "青岛市第八人民医院", "zh"),
            _row("cn-bd-lab", "china_pdf", "保定市第一中心医院", "zh"),
            _row("cn-bd-endo", "china_pdf", "保定市第一中心医院", "zh"),
        ]
        scope._catalog.cache_clear()
        cls.addClassCleanup(scope._catalog.cache_clear)
        with patch.object(scope, "jsonl", return_value=rows):
            scope._catalog()

    def test_local_scope_survives_missing_or_invented_model_values(self):
        self.assertEqual(
            resolve_filters("根据 MedlinePlus，ALT 是什么？"), {"collection": "medlineplus"}
        )
        self.assertEqual(
            resolve_filters("青岛市第八人民医院的手册怎么采血？", {"organization": "别的医院"}),
            {"source_id": "cn-qd8"},
        )
        self.assertEqual(
            resolve_filters("只查保定市第一中心医院的资料", {"organization": "保定市第一中心医院"}),
            {"organization": "保定市第一中心医院"},
        )
        self.assertEqual(resolve_filters("根据 CN-QD8，血糖的参考值？"), {"source_id": "cn-qd8"})
        self.assertEqual(resolve_filters("请查 h3-alt"), {"source_id": "h3-alt"})

    def test_english_sources(self):
        self.assertEqual(
            resolve_filters("Only use sources from MedlinePlus"), {"collection": "medlineplus"}
        )
        self.assertEqual(
            resolve_filters("According to the CDC, what is HPV?"),
            {"organization": "Centers for Disease Control and Prevention"},
        )
        self.assertEqual(resolve_filters("language=zh, ALT 是什么？"), {"language": "zh"})

    def test_only_explicit_source_language(self):
        for question in ("只查英文资料，ALT 是什么？", "Use only English sources about ALT"):
            self.assertEqual(resolve_filters(question), {"language": "en"})
        self.assertEqual(
            resolve_filters("According to Health3, use sources in English", {"language": "en"}),
            {"collection": "health3", "language": "en"},
        )
        self.assertEqual(
            resolve_filters("只看中文文献，用英文回答", {"language": "英文"}), {"language": "zh"}
        )

    def test_open_query_ignores_model_hallucinations(self):
        for question in (
            "血糖偏高怎么办？",
            "用英文回答",
            "ALT 英文名是什么？",
            "Explain ALT in English.",
        ):
            with self.subTest(question=question):
                self.assertEqual(
                    resolve_filters(question, {"language": "en", "collection": "health3"}), {}
                )

    def test_unsupported_scope_never_falls_back_to_all(self):
        for question in (
            "只查青岛市第九人民医院",
            "只查法文资料",
            "来源：UnknownDB",
            "只查MedlinePlus和未知来源",
            "根据中国医学科学院，血常规结果是什么？",
            "根据 cn-unknown 的手册",
            "According to Example Hospital, what is ALT?",
            "只看 MedlinePlus 和 Health3",
            "只查 MedlinePlus 的中文资料",
            "只看英文资料和中文资料",
            "排除 MedlinePlus",
            "Exclude Health3",
        ):
            with self.subTest(question=question), self.assertRaises(ScopeError):
                resolve_filters(question)
        with self.assertRaises(ScopeError):
            resolve_filters("根据 FooBar 查询", {"organization": "FooBar"})
