"""Local checks for source cards, including corrected and multi-source records."""

import unittest

from medlens.loading.base import INPUT, checksum
from medlens.qa.links import source_links


class SourceLinksTests(unittest.TestCase):
    def test_urls_and_string_contract(self):
        item = source_links({"source_url": "https://example.org/path?a=1#b"})
        self.assertEqual(item["url"], "https://example.org/path?a=1#b")
        self.assertEqual(set(item), {"source", "collection", "title", "locator", "url", "local_href"})
        self.assertTrue(all(isinstance(x, str) for x in item.values()))
        for url in (
            "file:///D:/private",
            "javascript:alert(1)",
            "//example.org",
            "http://",
            "https://name:password@example.org/",
            "https://abc\\@host",
            "https://[",
            "https://example.org:bad",
            "https://a b/",
            "https://a\nb/",
            None,
        ):
            with self.subTest(url=url):
                self.assertEqual(source_links({"source_url": url})["url"], "")

    def test_table_span_and_heading(self):
        data = {
            "collection": "china_web",
            "locator": "第 1 段",
            "heading": "样例",
            "table_number": 2,
            "row_start": 5,
            "row_end": 7,
        }
        self.assertEqual(source_links(data)["locator"], "第 1 段 · 表 2 · 行 5–7 · 样例")

    def test_mixed_ai_references_do_not_imply_one_source(self):
        a = {"url": "https://a.example/", "path": "ai_curated/raw/example.json", "record": 9}
        b = {"url": "https://b.example/", "path": "ai_curated/corrections.json", "record": 2}
        meta = {
            "collection": "ai_curated",
            "organization": "机构资料",
            "source_url": a["url"],
            "path": a["path"],
            "evidence_refs": [a, b, a],
        }
        result = source_links(meta)
        self.assertIn("AI 整理稿", result["source"])
        self.assertEqual(result["locator"], "raw/example.json · 第 9 条 / corrections.json · 第 2 条")
        self.assertEqual((result["url"], result["local_href"]), ("", ""))
        corrected = source_links(dict(meta, evidence_refs=[b]))
        self.assertEqual(corrected["url"], b["url"])
        self.assertEqual(corrected["locator"], "corrections.json · 第 2 条")

    @unittest.skipUnless((INPUT / "china_pdf/raw/sysu7.pdf").is_file(), "Local manual not installed")
    def test_manual_hash_page_and_unsafe_paths(self):
        name = "china_pdf/raw/sysu7.pdf"
        meta = {
            "collection": "china_pdf",
            "page": 7,
            "path": name,
            "original_sha256": checksum(INPUT / name),
        }
        local = "../../knowledge/china_pdf/raw/sysu7.pdf"
        self.assertEqual(source_links(meta)["local_href"], local + "#page=7")
        for page in (0, -1, True, "7&bad"):
            self.assertEqual(source_links(dict(meta, page=page))["local_href"], local)
        self.assertFalse(source_links(dict(meta, original_sha256="0" * 64))["local_href"])
        for path in (
            "china_pdf/raw/../../" + name,
            "../knowledge/" + name,
            str(INPUT / name),
            "china_pdf/raw/..\\raw\\sysu7.pdf",
            "china_pdf/raw/unknown.pdf",
            "//server/share.pdf",
        ):
            with self.subTest(path=path):
                self.assertEqual(source_links(dict(meta, path=path))["local_href"], "")


if __name__ == "__main__":
    unittest.main()
