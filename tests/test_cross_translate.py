"""Validate English query handling without network access or medical evidence."""

import unittest
from unittest.mock import patch

from medlens.benchmark.cross_translate import translate, validate


class CrossTranslation(unittest.TestCase):
    def test_valid_term(self):
        q = "两种样本能测皮质醇吗？"
        t = {
            "english": "Can cortisol be tested in two types of samples?",
            "terms": [{"zh": "皮质醇", "en": "cortisol"}],
        }
        self.assertEqual(validate(q, t), t)

    def test_no_unseen_entities_or_extra_answers(self):
        q = "哪项检验能说明铁储备？"
        t = {"english": "Which test reflects iron stores?", "terms": []}
        for invalid in [
            {**t, "answer": "not part of a query"},
            {**t, "english": "A declarative answer."},
            {**t, "terms": [{"zh": "未出现", "en": "unknown"}]},
            {**t, "terms": [{"zh": "铁储备", "en": "铁"}]},
        ]:
            with self.assertRaises(ValueError):
                validate(q, invalid)

    @patch("medlens.benchmark.cross_translate.ask")
    def test_only_question_on_wire(self, ask):
        import json

        q = "查询样本采集条件？"
        translate(q)
        self.assertEqual(json.loads(ask.call_args.args[2]), {"question": q})
