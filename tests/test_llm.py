"""Validate configuration locally. Never use live endpoints or credentials."""

import os
import unittest
from unittest.mock import patch

from medlens import llm

URL = "https://example.test/v1"
CONFIG = {"MEDLENS_BASE_URL": URL + "/", "MEDLENS_API_KEY": "dummy"}


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.enterContext(patch.object(llm, "_file", return_value={}))
        self.enterContext(patch.object(llm, "MODEL", "test-model"))

    def test_explicit_url_required(self):
        for addr in (
            "",
            "http://example.test",
            "https://",
            "https://user@example.test",
            "https://example.test?k=v",
            "https://example.test#tag",
            "https://example.test:bad",
            "https://example.test\\other",
            "https://[",
        ):
            with (
                self.subTest(addr=addr),
                patch.dict(os.environ, {**CONFIG, "MEDLENS_BASE_URL": addr}),
                self.assertRaises(llm.ConfigurationError),
            ):
                llm.credentials()

    def test_single_source_only(self):
        llm._file.return_value = CONFIG
        self.assertEqual(llm.credentials(), (URL, "dummy"))
        for k, v in CONFIG.items():
            with patch.dict(os.environ, {k: v}), self.assertRaises(llm.ConfigurationError):
                llm.credentials()

    def test_no_implicit_network_fallback(self):
        with patch.object(llm, "ChatOpenAI") as mock:
            with self.assertRaises(llm.ConfigurationError), llm.chat():
                self.fail("Missing settings must stop the request")
            mock.assert_not_called()
        with patch.dict(os.environ, CONFIG):
            self.assertEqual(llm.credentials("test-judge"), (URL, "dummy"))
            with self.assertRaises(llm.ConfigurationError):
                llm.credentials("<unset:MEDLENS_QWEN_MODEL>")
