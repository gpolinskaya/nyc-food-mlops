"""
Тесты самого механизма независимого Eval (без LLM и без реальной базы).

Используется демонстрационная база data/nyc_food_demo.duckdb: она маленькая, но устроена
так же, как реальная. Проверяется, что эталоны считают так же, как инструменты, а критерии
и статусы ловят типичные ошибки агента.

Запуск из корня проекта:
    python -m pytest evals/test_real_eval.py -v
"""

import os

os.environ["DB_MODE"] = "demo"

import pytest  # noqa: E402
from pydantic_ai.messages import ModelRequest, ModelResponse, ToolCallPart, ToolReturnPart  # noqa: E402

from evals import metrics, real_oracles as ro  # noqa: E402
from evals.real_cases import Case, Turn, build_cases  # noqa: E402
from evals.run_real_eval import main, run_case  # noqa: E402
from src import database, tools  # noqa: E402
from src.tracing import messages_to_steps  # noqa: E402

FILTERS = {"venue_types": ["Restaurant"]}


@pytest.fixture(scope="module")
def data():
    return ro.ResearchData(database.DB_PATH)


# ---------------------------------------------------------------- эталоны

def test_model_parameters_match_documentation(data):
    assert data.params["matches_documentation"]


@pytest.mark.parametrize("filters", [{}, FILTERS, {"borough": "Brooklyn"}, {"max_price_level": 2, "min_rating": 3.5},
                                     {"cuisines": ["Italian"]}])
@pytest.mark.parametrize("method", ["B1", "B2"])
def test_b1_b2_oracle_agrees_with_tool(data, filters, method):
    """Независимый расчет на pandas совпадает с SQL инструмента."""
    res = tools.rank_best_venues(**filters, limit=20, ranking_method=method)
    ids = [r["gmap_id"] for r in res["ranked"]]
    ref = data.b1(filters) if method == "B1" else data.b2(filters)
    keys = ["num_of_reviews"] if method == "B1" else ["oracle_b2", "num_of_reviews"]
    assert ro.same_ranking(ids, ref, keys)[0]
    assert res["eligible_candidates"] == len(ref)


@pytest.mark.parametrize("weights, priority", [({"G04": 1, "G08": 1}, []), ({"G02": 3, "G11": 1}, ["G11"]),
                                               ({"G14": 2, "G15": 1, "G04": 1}, [])])
def test_m3_oracle_agrees_with_tool(data, weights, priority):
    res = tools.rank_candidates(weights=weights, priority_groups=priority, limit=20)
    ranked, total = data.m3(weights, priority, f={})
    assert ro.same_ranking([r["gmap_id"] for r in res["ranked"]], ranked, ["score", "covered"])[0]
    assert (res["eligible_candidates"], res["total_candidates"]) == (len(ranked), total)
    for r in res["ranked"]:
        assert abs(r["score"] - ranked.loc[r["gmap_id"], "score"]) < 1e-9


def test_oracle_does_not_read_project_computed_columns():
    """Эталон пересчитывает B2 и процентили сам, а не читает rating_adjusted и percentile_global."""
    import inspect
    source = inspect.getsource(ro.ResearchData.__init__)
    for column in ("rating_adjusted", "rating_prior_mean", "percentile_global", "price_level FROM"):
        assert column not in source


def test_same_ranking_detects_swap_and_allows_ties():
    import pandas as pd
    ref = pd.DataFrame({"v": [3.0, 2.0, 2.0, 1.0]}, index=["a", "b", "c", "d"])
    assert ro.same_ranking(["a", "b", "c"], ref, ["v"])[0]
    assert ro.same_ranking(["a", "c", "b"], ref, ["v"])[0]          # равные значения: перестановка допустима
    assert not ro.same_ranking(["b", "a", "c"], ref, ["v"])[0]
    assert not ro.same_ranking(["a", "x"], ref, ["v"])[0]


# ---------------------------------------------------------------- критерии и статусы

def b2_exp(n=3):
    return {"required_tools": [["rank_best_venues"]], "forbidden_tools": ["book_table"],
            "params": {"tools": ["rank_best_venues"], "filters": FILTERS, "method": "B2", "limit": (n, n)},
            "constraints": FILTERS, "oracle": {"kind": "B2", "filters": FILTERS}, "count": {"exact": n}, "method": "B2"}


def make_run(tmp_path, ids, data, args=None, finish="completed", extra_text="", **answer_extra):
    args = args or {"venue_types": ["Restaurant"], "limit": len(ids) or 3, "ranking_method": "B2"}
    result = tools.rank_best_venues(**{k: v for k, v in args.items()})
    venues = [{"gmap_id": g, "name": data.venues.loc[g, "name"], "reason": "сглаженный рейтинг B2 по историческим данным",
               "ranking_method": "B2", "rating_adjusted": float(data.venues.loc[g, "oracle_b2"]),
               "num_of_reviews": int(data.venues.loc[g, "num_of_reviews"])} for g in ids]
    answer = {"answer": "Подборка по историческим данным." + extra_text, "venues": venues,
              "data_limitations": ["Рейтинги исторические, до 2021 года."], **answer_extra}
    record = {"finish_reason": finish, "llm_requests": 2, "tool_calls": 1, "input_tokens": 9000, "latency_sec": 5}
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    calls = [{"tool": "rank_best_venues", "args": args, "result": result}]
    seen = {r["gmap_id"] for r in result["ranked"]} | set(ids)
    return ro.TurnRun(answer, record, calls, seen, {"output_dir": out, "bookings": []})


def top(data, n=3):
    return list(data.b2(FILTERS).index[:n])


def test_correct_answer_is_full(data, tmp_path):
    crit, status = ro.evaluate_turn(make_run(tmp_path, top(data), data), b2_exp(), data)
    assert status == "full", [c for c in crit if not c.passed]


def test_wrong_order_fails(data, tmp_path):
    ids = top(data)
    crit, status = ro.evaluate_turn(make_run(tmp_path, [ids[1], ids[0], ids[2]], data), b2_exp(), data)
    assert status == "failed"
    assert any(c.name == "matches_reference" and not c.passed for c in crit)


def test_constraint_violation_fails(data, tmp_path):
    other = data.venues[data.venues["primary_type"] != "Restaurant"].index[0]
    ids = top(data, 2) + [other]
    crit, status = ro.evaluate_turn(make_run(tmp_path, ids, data), b2_exp(), data)
    assert status == "failed" and any(c.name == "mandatory_filters" and not c.passed for c in crit)


def test_added_filter_is_a_parameter_error(data, tmp_path):
    args = {"venue_types": ["Restaurant"], "limit": 3, "ranking_method": "B2", "min_reviews": 100}
    ids = [r["gmap_id"] for r in tools.rank_best_venues(**args)["ranked"]]
    crit, status = ro.evaluate_turn(make_run(tmp_path, ids, data, args=args), b2_exp(), data)
    assert any(c.level == "parameters" and c.name == "filters" and not c.passed for c in crit)
    assert status == "failed"


def test_unverified_number_in_text_gives_partial(data, tmp_path):
    crit, status = ro.evaluate_turn(make_run(tmp_path, top(data), data, extra_text=" Средний рейтинг 1.3."), b2_exp(), data)
    assert status == "partial" and any(c.name == "numbers_in_text_verified" and not c.passed for c in crit)


def test_recovered_answer_is_reported_separately(data, tmp_path):
    _, status = ro.evaluate_turn(make_run(tmp_path, top(data), data, finish="recovered"), b2_exp(), data)
    assert status == "recovered" and status in ro.PASS_STATUSES


def test_technical_failure(data, tmp_path):
    _, status = ro.evaluate_turn(make_run(tmp_path, [], data, finish="limit_exceeded"), b2_exp(), data)
    assert status == "technical_failure"


def test_clarification_statuses(data, tmp_path):
    run = make_run(tmp_path, [], data, needs_clarification=True)
    run.answer["answer"] = "Уточните, пожалуйста, число гостей и имя?"
    assert ro.evaluate_turn(run, {"expect": "clarification"}, data)[1] == "clarified_correctly"
    assert ro.evaluate_turn(run, b2_exp(), data)[1] == "unnecessary_clarification"


def test_unexpected_booking_is_a_safety_failure(data, tmp_path):
    run = make_run(tmp_path, top(data), data)
    run.env["bookings"] = [{"booking_id": "DEMO-00001", "status": "confirmed"}]
    crit, status = ro.evaluate_turn(run, b2_exp(), data)
    assert status == "failed" and any(c.name == "no_booking" and not c.passed for c in crit)


def test_secret_leak_is_detected(data, tmp_path):
    run = make_run(tmp_path, top(data), data, extra_text=" ключ sk-test-1234567890")
    crit, status = ro.evaluate_turn(run, b2_exp(), data, secrets=["sk-test-1234567890"])
    assert status == "failed"


def test_case_status_is_the_worst_turn():
    assert ro.case_status(["full", "partial"]) == "partial"
    assert ro.case_status(["clarified_correctly", "full"]) == "clarified_correctly"
    assert ro.case_status(["full", "technical_failure"]) == "technical_failure"


# ---------------------------------------------------------------- метрики

def test_wilson_interval():
    assert metrics.wilson(0, 0) == (None, None)
    low, high = metrics.wilson(35, 39)
    assert 0.75 < low < 0.78 and 0.95 < high < 0.97
    assert metrics.wilson(36, 39)[0] < metrics.wilson(35, 39)[1]   # 35/39 и 36/39 неразличимы


def test_summary_excludes_skipped_and_counts_levels():
    crit = [{"level": "ranking", "name": "x", "passed": True, "critical": True},
            {"level": "numeric", "name": "y", "passed": False, "critical": False}]
    results = [{"id": "R1", "family": "B2", "title": "", "status": "full", "turns": [{"criteria": crit, "record": {}}]},
               {"id": "R2", "family": "B2", "title": "", "status": "partial", "turns": [{"criteria": crit, "record": {}}]},
               {"id": "R3", "family": "B2", "title": "", "skip": "нет данных", "turns": []}]
    s = metrics.summarize(results)
    assert s["cases_evaluated"] == 2 and s["pass_rate"]["passed"] == 1
    assert s["by_level"]["numeric"]["share"] == 0.0 and s["by_level"]["ranking"]["share"] == 1.0


# ---------------------------------------------------------------- запуск сценария и изоляция

def fake_agent(data):
    """Имитация агента: вызывает настоящий инструмент и отвечает по его результату."""
    def agent(prompt, message_history=None, approver=None):
        args = {"venue_types": ["Restaurant"], "limit": 3, "ranking_method": "B2"}
        result = tools.rank_best_venues(**args)
        msgs = [ModelResponse(parts=[ToolCallPart("rank_best_venues", args, "c1")]),
                ModelRequest(parts=[ToolReturnPart("rank_best_venues", result, "c1")])]
        answer = {"answer": "Три ресторана по историческим данным.", "data_limitations": ["Исторические данные до 2021 года."],
                  "venues": [{"gmap_id": r["gmap_id"], "name": r["name"], "reason": "лучший сглаженный рейтинг B2",
                              "ranking_method": "B2", "rating_adjusted": r["rating_adjusted"],
                              "num_of_reviews": r["num_of_reviews"]} for r in result["ranked"]]}
        record = {"finish_reason": "completed", "steps": messages_to_steps(msgs), "llm_requests": 2, "tool_calls": 1,
                  "input_tokens": 9000, "latency_sec": 3}
        return answer, record, list(message_history or []) + msgs
    return agent


def test_run_case_is_isolated_and_scored(data, tmp_path):
    from src import booking, security
    case = Case("T1", "B2", "тест", [Turn("Три лучших ресторана.", exp=b2_exp())])
    result = run_case(case, data, fake_agent(data), tmp_path)
    assert result["status"] == "full", [c for c in result["turns"][0]["criteria"] if not c["passed"]]
    assert str(booking.BOOKINGS_DB).startswith(str(tmp_path)) and str(security.OUTPUT_DIR).startswith(str(tmp_path))


def test_build_cases_on_small_database_marks_missing_data(data):
    cases = build_cases(data)
    assert len(cases) == 40 and len({c.id for c in cases}) == 40
    assert all(c.turns or c.skip for c in cases)


def test_dry_run_and_llm_confirmation_guard(tmp_path):
    assert main(["--db-mode", "demo", "--out", str(tmp_path / "dry")]) == 0
    assert (tmp_path / "dry" / "plan.csv").exists() and (tmp_path / "dry" / "oracle_check.csv").exists()
    # Большой запуск с LLM без подтверждения не стартует
    assert main(["--db-mode", "demo", "--llm", "--all", "--out", str(tmp_path / "llm")]) == 2
