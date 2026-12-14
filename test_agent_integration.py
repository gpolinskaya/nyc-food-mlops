"""Проверки интеграции без вызова внешней LLM и без записи рабочей базы."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
from pydantic import ValidationError
from src.agent import validate_answer, restore_rankings, action_results, deny_all, run_agent
from src.schemas import AgentAnswer, Venue
from src.tools import AgentDeps
from src import tracing
from src.prompts import PROMPT_VERSION, SYSTEM_PROMPT


def msg(tool, data):
    return NS(parts=[NS(part_kind="tool-return", tool_name=tool, content=data, tool_call_id="test")])


def venue(gmap_id="a", **kwargs):
    return Venue(gmap_id=gmap_id, name="Wrong name", reason="Причина", **kwargs)


class TestAgentIntegration(unittest.TestCase):
    def setUp(self):
        self.deps = AgentDeps()
        self.rows = [{"gmap_id": "a", "name": "A", "rank": 1, "rating_adjusted": 4.2, "num_of_reviews": 30}, {"gmap_id": "b", "name": "B", "rank": 2, "rating_adjusted": 4.1, "num_of_reviews": 100}]
        self.ranking = {"ranking_id": "r", "ranking_method": "B2", "ranked": self.rows, "cuisine_note": "Кухня известна не всем"}
        self.history = [msg("rank_best_venues", self.ranking)]
        restore_rankings(self.deps, self.history)

    def validate(self, **kwargs):
        return validate_answer(AgentAnswer(answer="Ответ", **kwargs), self.deps, self.history, self.history)

    def test_schema_b2_range(self):
        with self.assertRaises(ValidationError):
            venue(rating_adjusted=5.1)

    def test_schema_m3_range(self):
        with self.assertRaises(ValidationError):
            venue(score=1.1)

    def test_b2_canonical(self):
        a = self.validate(venues=[venue(score=0.9, rating_adjusted=5)], ranking_id="r")
        self.assertEqual(a.venues[0].name, "A")
        self.assertEqual(a.venues[0].rating_adjusted, 4.2)
        self.assertIsNone(a.venues[0].score)
        self.assertEqual(a.venues[0].ranking_method, "B2")
        self.assertEqual(a.venues[0].num_of_reviews, 30)
        self.assertIn(self.ranking["cuisine_note"], a.data_limitations)

    def test_b1_canonical(self):
        self.deps.ranking_results["r"]["ranking_method"] = "B1"
        v = self.validate(venues=[venue()], ranking_id="r").venues[0]
        self.assertIsNone(v.rating_adjusted)
        self.assertEqual(v.num_of_reviews, 30)

    def test_m3_canonical(self):
        r = self.deps.ranking_results["r"]
        r["ranking_method"] = "M3"
        r["ranked"][0].update(score=0.74, coverage=0.8)
        v = self.validate(venues=[venue()], ranking_id="r").venues[0]
        self.assertEqual((v.score, v.coverage), (0.74, 0.8))
        self.assertIsNone(v.rating_adjusted)

    def test_unknown_ranking(self):
        with self.assertRaises(ValueError):
            self.validate(ranking_id="unknown")

    def test_unknown_venue(self):
        with self.assertRaises(ValueError):
            self.validate(venues=[venue("z")], ranking_id="r")

    def test_order(self):
        with self.assertRaises(ValueError):
            self.validate(venues=[venue("b"), venue("a")], ranking_id="r")

    def test_duplicates(self):
        with self.assertRaises(ValueError):
            self.validate(venues=[venue(), venue()], ranking_id="r")

    def test_unranked_search(self):
        self.history.append(msg("search_venues", {"venues": self.rows}))
        v = self.validate(venues=[venue()]).venues[0]
        self.assertEqual(v.name, "A")
        self.assertIsNone(v.ranking_method)

    def test_unranked_score(self):
        self.history.append(msg("search_venues", {"venues": self.rows}))
        with self.assertRaises(ValueError):
            self.validate(venues=[venue(score=0.9)])

    def test_fabricated_file(self):
        with self.assertRaises(ValueError):
            self.validate(saved_file="not_saved.csv")

    def test_fabricated_booking(self):
        with self.assertRaises(ValueError):
            self.validate(booking_ids=["DEMO-00001"])

    def test_actual_actions(self):
        self.history.extend([msg("save_recommendations", {"saved": "a.csv"}), msg("book_table", {"demo": True, "status": "confirmed", "booking_id": "DEMO-00001"})])
        a = self.validate()
        self.assertEqual(a.saved_file, "a.csv")
        self.assertEqual(a.booking_ids, ["DEMO-00001"])

    def test_rejected_action(self):
        self.assertEqual(action_results([msg("book_table", {"demo": True, "status": "rejected", "booking_id": "DEMO-00001"})]), ([], []))

    def test_old_action_not_current(self):
        self.history.append(msg("save_recommendations", {"saved": "old.csv"}))
        a = validate_answer(AgentAnswer(answer="Ответ"), self.deps, self.history, [])
        self.assertIsNone(a.saved_file)

    def test_restore_copy(self):
        self.deps.ranking_results["r"]["ranked"][0]["name"] = "Changed"
        self.assertEqual(self.rows[0]["name"], "A")

    def test_deny_default(self):
        self.assertIs(deny_all({}), False)

    def test_prompt_routing(self):
        self.assertEqual(PROMPT_VERSION, "V2.6")
        for name in ("rank_best_venues", "rank_candidates", "B1", "B2", "M3", "ranking_id"):
            self.assertIn(name, SYSTEM_PROMPT)

    def test_trace_write(self):
        with TemporaryDirectory() as tmp, patch.object(tracing, "TRACES_DIR", Path(tmp)):
            path = tracing.save_trace({"answer": "тест"})
            self.assertTrue(path.is_file())
            self.assertEqual(len(list(Path(tmp).iterdir())), 1)

    def test_initialization_error(self):
        with patch("src.agent.build_agent", side_effect=RuntimeError("secret")), patch("src.agent.save_trace", return_value=Path("test.json")):
            answer, record, history = run_agent("test")
            self.assertEqual(record["finish_reason"], "error")
            self.assertNotIn("secret", answer.answer)
            self.assertEqual(history, [])


if __name__ == "__main__":
    unittest.main()
