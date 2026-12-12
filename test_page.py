import json
import unittest
from unittest.mock import patch

import httpx
from streamlit.testing.v1 import AppTest

from picks_client import ROOT, lookup, validate


class ReviewerTest(unittest.TestCase):
    def setUp(self):
        self.body = json.loads((ROOT / "saved_responses" / "known_member_200.json").read_text())
        self.member = self.body["user_id"]

    def test_bad_rows(self):
        rows = self.body["recommendations"]
        a = rows[2].pop("title_id")
        self.assertIn("3", validate(self.member, self.body))
        rows[2]["title_id"] = rows[1]["title_id"]
        self.assertIn("Repeated", validate(self.member, self.body))
        rows[2]["title_id"] = a
        rows.pop()
        self.assertIn("10", validate(self.member, self.body))

    @patch("httpx.Client.get")
    def test_timeout(self, get):
        get.side_effect = httpx.ReadTimeout("test")
        result = lookup(self.member)
        self.assertGreater(result.ms, 0)
        self.assertTrue(result.error)
        self.assertFalse(result.rows)

    @patch("httpx.Client.get")
    def test_rerun_and_404(self, get):
        get.return_value = httpx.Response(200, json=self.body)
        page = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=15).run()
        page.text_input[0].set_value(self.member)
        for n in (1, 2):
            page.button[0].click().run()
            self.assertFalse(page.exception)
            self.assertEqual(get.call_count, n)
            self.assertTrue(get.call_args.args[0].endswith("/recommendations/" + self.member))
            self.assertIn("latency_ms", page.caption[-1].value)
            frame = page.table[0].value
            for k in ("title_id", "title_name", "primary_genre"):
                self.assertEqual(list(frame[k]), [r[k] for r in self.body["recommendations"]])
        get.return_value = httpx.Response(404, json={"user_id": "M-99999", "detail": "Member not found"})
        page.text_input[0].set_value("M-99999")
        page.button[0].click().run()
        self.assertFalse(page.table)
        self.assertEqual(page.error[0].value, "Member not found")
