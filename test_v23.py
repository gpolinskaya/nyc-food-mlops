"""Регрессии V2.3 без обращения к LLM."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
from src.agent import validate_answer, build_agent
from src.schemas import AgentAnswer, Venue
from src.tools import AgentDeps
from src.limits import MAX_OUTPUT_TOKENS

class TestV23(unittest.TestCase):
    def validate(self, data, gid="a"):
        messages = [NS(parts=[NS(part_kind="tool-return", tool_name="get_review_evidence", content=data)])]
        answer = AgentAnswer(answer="Ответ", venues=[Venue(gmap_id=gid, name="Wrong", reason="Отзывы")])
        return validate_answer(answer, AgentDeps(), messages, messages)

    def test_evidence_venue(self):
        with patch("src.agent.query", return_value=[{"gmap_id":"a", "name":"A", "num_of_reviews":13}]) as q:
            v = self.validate({"gmap_id":"a", "reviews":[{"text":"example"}]}).venues[0]
            self.assertEqual((v.name, v.num_of_reviews), ("A", 13))
            self.assertIsNone(v.score)
            self.assertEqual(q.call_args.args[1], ["a"])

    def test_unknown_id(self):
        with patch("src.agent.query") as q:
            with self.assertRaises(ValueError):
                self.validate({"gmap_id":"a", "reviews":[]}, "b")
            q.assert_not_called()

    def test_error_evidence(self):
        with patch("src.agent.query") as q:
            with self.assertRaises(ValueError):
                self.validate({"gmap_id":"a", "reviews":[], "error":"bad"})
            q.assert_not_called()

    def test_missing_database_row(self):
        with patch("src.agent.query", return_value=[]):
            with self.assertRaises(ValueError):
                self.validate({"gmap_id":"a", "reviews":[]})

    def test_duplicate_database_row(self):
        row = {"gmap_id":"a", "name":"A"}
        with patch("src.agent.query", return_value=[row,row]):
            with self.assertRaises(ValueError):
                self.validate({"gmap_id":"a", "reviews":[]})

    def test_model_output_limit(self):
        with patch("src.agent.Agent") as factory:
            build_agent("test")
            self.assertEqual(factory.call_args.kwargs["model_settings"]["max_tokens"], 4096)
            self.assertEqual(MAX_OUTPUT_TOKENS, 4096)

if __name__ == "__main__":
    unittest.main()
