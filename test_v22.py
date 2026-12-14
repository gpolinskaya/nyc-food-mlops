"""Регрессионные тесты V2.2 без внешней LLM."""
import unittest
from types import SimpleNamespace as NS
from src.schemas import AgentAnswer
from src.tracing import messages_to_steps


class TestV22(unittest.TestCase):
    def test_none_strings(self):
        for value in ("None", "null", " NULL ", "NONE", None):
            with self.subTest(value=value):
                a = AgentAnswer(answer="Ответ", ranking_id=value, saved_file=value)
                self.assertIsNone(a.ranking_id)
                self.assertIsNone(a.saved_file)

    def test_real_identifiers(self):
        a = AgentAnswer(answer="Ответ", ranking_id="abc123", saved_file="none.json")
        self.assertEqual(a.ranking_id, "abc123")
        self.assertEqual(a.saved_file, "none.json")

    def test_defaults(self):
        a = AgentAnswer(answer="Ответ")
        self.assertIsNone(a.ranking_id)
        self.assertIsNone(a.saved_file)

    def test_trace_success_despite_truncation(self):
        part = NS(part_kind="tool-return", tool_name="get_review_evidence", tool_call_id="1", content={"gmap_id": "a", "reviews": ["x" * 4000]})
        step = messages_to_steps([NS(parts=[part])])[0]
        self.assertTrue(step["tool_success"])
        self.assertEqual(step["gmap_id"], "a")
        self.assertEqual(len(step["content"]), 3000)

    def test_trace_error(self):
        for content in ({"error": "bad"}, {"errors": ["bad"]}):
            part = NS(part_kind="tool-return", tool_name="test", tool_call_id="1", content=content)
            self.assertFalse(messages_to_steps([NS(parts=[part])])[0]["tool_success"])
