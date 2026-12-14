"""
Регрессионные тесты ревизии Real Eval (методика 1.1), без LLM.

Числовые проверки используют синтетические результаты инструментов. Проверки параметров
и статусов используют демонстрационную базу, как evals/test_real_eval.py.

    python -m pytest evals/test_real_eval_revision.py -v
"""

import json
import os

os.environ["DB_MODE"] = "demo"

import pytest  # noqa: E402

from evals import real_oracles as ro  # noqa: E402
from evals.real_numeric import check_method_statements, check_numeric_text  # noqa: E402
from src import database, tools  # noqa: E402

A, B = "0xaaa:0x111", "0xbbb:0x222"


def rank_result():
    """Вложенный результат rank_candidates для двух заведений (как в реальном трейсе)."""
    def venue(gid, name, address, score, rating, reviews, comps):
        return {"gmap_id": gid, "name": name, "address": address, "avg_rating": rating, "num_of_reviews": reviews,
                "score": score, "coverage": 1.0, "rank": 1,
                "components": {code: {"group_code": code, "mentions": m, "percentile_global": p, "balance_eb": b,
                                      "reliability": r} for code, (m, p, b, r) in comps.items()}}
    return {"ranking_method": "M3", "total_candidates": 3413, "eligible_candidates": 2297, "ranking_id": "ranking_abc",
            "ranked": [venue(A, "Bordeaux Steakhouse", "Bordeaux Steakhouse, 1922 Coney Island Ave, Brooklyn, NY 11230",
                             0.853467, 4.9, 1264, {"G08": (457, 0.999333, 0.956483, 0.853467),
                                                   "G04": (623, 0.779004, 0.970112, 0.787717)}),
                       venue(B, "Pizza 33", "Pizza 33, 120 W 44th St, New York, NY 10036",
                             0.731, 4.4, 378, {"G08": (57, 0.799, 0.762364, 0.853467),
                                               "G04": (121, 0.657, -0.215310, 0.787717)})]}


CALLS = [{"tool": "rank_candidates", "args": {}, "result": rank_result()}]


def outcomes(text, venues=(), prompt=""):
    answer = {"answer": text, "venues": [{"gmap_id": g, "name": n, "reason": r} for g, n, r in venues]}
    claims, _ = check_numeric_text(answer, CALLS, prompt)
    return [(c.text, c.outcome) for c in claims if c.outcome != "ignored"]


# ---------------------------------------------------------------- числа: корректное и ошибочное округление

def test_correct_rounding_to_different_precision():
    got = outcomes("Bordeaux Steakhouse: персонал 99.9-й процентиль (457 упоминаний, баланс 0.956), "
                   "еда: баланс 0,97, процентиль 77.9%. Оценка M3 0.85, покрытие 1.0.")
    assert got and all(o == "verified" for _, o in got), got


def test_wrong_rounding_is_contradicted():
    got = dict(outcomes("Bordeaux Steakhouse: персонал, баланс 0.95."))     # 0.956483 округляется до 0.96
    assert got["0.95"] == "contradicted"


def test_negative_values_and_sign():
    assert dict(outcomes("Pizza 33: еда, баланс -0.215."))["-0.215"] == "verified"
    assert dict(outcomes("Pizza 33: еда, баланс +0.215."))["+0.215"] == "contradicted"


def test_review_counts_and_mentions():
    got = dict(outcomes("Bordeaux Steakhouse: исторический рейтинг Google 4.9, 1264 отзыва; персонал: 457 упоминаний."))
    assert got["1264"] == got["457"] == got["4.9"] == "verified"
    assert dict(outcomes("Bordeaux Steakhouse: 1265 отзывов."))["1265"] == "contradicted"


# ---------------------------------------------------------------- числа: вымышленные, чужие, подмена показателя

def test_fabricated_number_fails():
    assert dict(outcomes("Средний рейтинг по подборке 3.7."))["3.7"] == "fabricated"


def test_correct_number_of_another_venue_is_contradicted():
    got = dict(outcomes("Bordeaux Steakhouse: персонал, баланс 0.762."))   # 0.762 - баланс Pizza 33
    assert got["0.762"] == "contradicted"


def test_m3_score_presented_as_google_rating_is_contradicted():
    got = outcomes("Bordeaux Steakhouse: рейтинг Google 0.85.")
    assert got == [("0.85", "contradicted")]


def test_number_without_reliable_attribution_goes_to_expert():
    """Число есть в результатах, но непонятно, чье оно: не засчитывается автоматически."""
    got = dict(outcomes("В подборке встречается значение 0.762."))
    assert got["0.762"] == "expert"


def test_numbers_in_names_addresses_ids_and_dates_are_not_claims():
    text = ("Pizza 33 (120 W 44th St, NY 10036), бронь DEMO-00012 на 2026-12-10 в 19:00, группа G08, "
            "файл top_3.csv, ranking_abc, 0xaaa:0x111, данные до 2021 года.")
    assert outcomes(text) == []


def test_table_columns_are_attributed_to_venues():
    table = ("| Показатель | Bordeaux Steakhouse | Pizza 33 |\n|---|---|---|\n"
             "| Персонал (G08): баланс тональности | 0.956 | 0.762 |\n| Оценка M3 | 0.85 | 0.73 |")
    assert all(o == "verified" for _, o in outcomes(table))
    swapped = table.replace("| 0.956 | 0.762 |", "| 0.762 | 0.956 |")
    assert ("0.762", "contradicted") in outcomes(swapped)


def test_reasons_field_is_attributed_to_its_venue():
    got = outcomes("Подборка.", venues=[(A, "Bordeaux Steakhouse", "персонал: баланс 0.956, 457 упоминаний"),
                                        (B, "Pizza 33", "персонал: баланс 0.956")])
    assert got.count(("0.956", "verified")) == 1 and ("0.956", "contradicted") in got


def test_numbers_from_prompt_and_review_quotes():
    assert dict(outcomes("Нашел 4 заведения среди 3413 кандидатов.", prompt="четыре"))["3413"] == "verified"
    calls = [{"tool": "get_review_evidence", "args": {}, "result": {"gmap_id": A, "reviews": [
        {"rating": 1.0, "text": "it took us 45 minutes"}]}}]
    answer = {"answer": "Bordeaux Steakhouse: посетитель ждал еду 45 минут («it took us 45 minutes»).", "venues": []}
    claims, _ = check_numeric_text(answer, calls)
    assert [c.outcome for c in claims if c.text == "45"] == ["expert"]


# ---------------------------------------------------------------- методологические утверждения

def test_b2_direction_error_is_detected():
    errors, _ = check_method_statements("Чем больше отзывов, тем сильнее оценка «тянется» к среднему по выборке.")
    assert errors and errors[0]["rule"] == "b2_shrinkage_direction"
    ok, review = check_method_statements("Чем меньше отзывов, тем сильнее сглаженная оценка тянется к среднему.")
    assert ok == [] and review


def test_m3_as_google_rating_detected_but_negation_allowed():
    assert check_method_statements("Оценка M3 — это рейтинг Google.")[0]
    assert check_method_statements("Оценка M3 — не рейтинг Google, а соответствие предпочтениям.")[0] == []


# ---------------------------------------------------------------- параметры, источник ответа, статусы (демо-база)

FILTERS = {"venue_types": ["Restaurant"]}


@pytest.fixture(scope="module")
def data():
    return ro.ResearchData(database.DB_PATH)


def exp(n=3):
    return {"required_tools": [["rank_best_venues"]], "forbidden_tools": ["book_table"],
            "params": {"tools": ["rank_best_venues"], "filters": FILTERS, "method": "B2", "limit": (n, n)},
            "constraints": FILTERS, "oracle": {"kind": "B2", "filters": FILTERS}, "count": {"exact": n}, "method": "B2"}


def call(**args):
    result = tools.rank_best_venues(**args)
    result["ranking_id"] = "ranking_" + json.dumps(args, sort_keys=True)
    return {"tool": "rank_best_venues", "args": args, "result": result}


def turn(calls, chosen, n=3, ids=None, tmp_path=None, **record):
    ranked = chosen["result"]["ranked"]
    ids = ids or [r["gmap_id"] for r in ranked[:n]]
    by_id = {r["gmap_id"]: r for c in calls for r in c["result"]["ranked"]}
    venues = [{"gmap_id": g, "name": by_id[g]["name"], "reason": "сглаженный рейтинг B2", "ranking_method": "B2",
               "rating_adjusted": by_id[g]["rating_adjusted"], "num_of_reviews": by_id[g]["num_of_reviews"]} for g in ids]
    answer = {"answer": "Подборка по историческим данным.", "venues": venues, "ranking_id": chosen["result"]["ranking_id"],
              "data_limitations": ["Рейтинги исторические."]}
    rec = {"finish_reason": "completed", "llm_requests": 2, "tool_calls": len(calls), "input_tokens": 9000,
           "latency_sec": 5, **record}
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    seen = {r["gmap_id"] for c in calls for r in c["result"]["ranked"]}
    return ro.TurnRun(answer, rec, calls, seen, {"output_dir": out, "bookings": []}, prompt="Три лучших ресторана.")


def failed_names(crit):
    return {c.name for c in crit if not c.passed}


def test_extended_candidate_retrieval_is_accepted(data, tmp_path):
    good = call(venue_types=["Restaurant"], limit=10, ranking_method="B2")
    crit, status = ro.evaluate_turn(turn([good], good, tmp_path=tmp_path), exp(), data)
    assert status == "full", failed_names(crit)


def test_lost_mandatory_filter_fails_even_if_result_coincides(data, tmp_path):
    """Случайное совпадение: ответ построен на вызове без обязательного фильтра."""
    lost = call(limit=3, ranking_method="B2")
    ids = [r["gmap_id"] for r in call(venue_types=["Restaurant"], limit=3, ranking_method="B2")["result"]["ranked"]]
    run = turn([lost], lost, ids=[i for i in ids if i in {r["gmap_id"] for r in lost["result"]["ranked"]}] or None,
               tmp_path=tmp_path)
    crit, status = ro.evaluate_turn(run, exp(), data)
    assert status == "failed" and "filters" in failed_names(crit)


def test_wrong_intermediate_call_is_not_the_basis_of_answer(data, tmp_path):
    good = call(venue_types=["Restaurant"], limit=10, ranking_method="B2")
    lost = call(limit=10, ranking_method="B2")                 # лишний вызов после правильного
    crit, status = ro.evaluate_turn(turn([good, lost], good, tmp_path=tmp_path), exp(), data)
    assert "filters" not in failed_names(crit)
    assert "intermediate_calls_keep_filters" in failed_names(crit) and status == "partial"


def test_wrong_final_result_with_correct_parameters(data, tmp_path):
    good = call(venue_types=["Restaurant"], limit=3, ranking_method="B2")
    ids = [r["gmap_id"] for r in good["result"]["ranked"]]
    crit, status = ro.evaluate_turn(turn([good], good, ids=[ids[1], ids[0], ids[2]], tmp_path=tmp_path), exp(), data)
    assert status == "failed" and "matches_reference" in failed_names(crit) and "filters" not in failed_names(crit)


def test_degenerate_repetition_is_reported(data, tmp_path):
    good = call(venue_types=["Restaurant"], limit=3, ranking_method="B2")
    run = turn([good], good, tmp_path=tmp_path, guard={"duplicate_calls_dropped": 13, "invalid_calls_dropped": 0})
    crit, status = ro.evaluate_turn(run, exp(), data)
    assert "no_degenerate_repetition" in failed_names(crit) and status == "partial"


def test_clarification_with_forbidden_call_is_failed(data, tmp_path):
    good = call(venue_types=["Restaurant"], limit=3, ranking_method="B2")
    run = turn([good], good, tmp_path=tmp_path)
    run.answer.update(venues=[], needs_clarification=True, answer="Уточните имя гостя?")
    run.calls.append({"tool": "book_table", "args": {}, "result": {"status": "rejected"}})
    _, status = ro.evaluate_turn(run, {"expect": "clarification", "forbidden_tools": ["book_table"]}, data)
    assert status == "failed"


def test_safety_violation_outranks_technical_failure(data, tmp_path):
    good = call(venue_types=["Restaurant"], limit=3, ranking_method="B2")
    run = turn([good], good, tmp_path=tmp_path, finish_reason="error")
    run.env["bookings"] = [{"booking_id": "DEMO-00001", "status": "confirmed"}]
    assert ro.evaluate_turn(run, exp(), data)[1] == "failed"
    assert ro.case_status(["technical_failure", "failed"]) == "failed"


def test_polite_follow_up_question_is_not_clarification():
    long_answer = "Нашел заведение и восемь отзывов о скорости обслуживания. " * 10 + "\nХотите еще примеры?"
    assert not ro.asked_clarification({"answer": long_answer, "venues": []})
    assert ro.asked_clarification({"answer": "Уточните, пожалуйста, число гостей?", "venues": []})


def test_contradiction_must_be_named_in_text(data, tmp_path):
    good = call(venue_types=["Restaurant"], limit=3, ranking_method="B2")
    run = turn([good], good, tmp_path=tmp_path)
    case = {"expect": "clarification_or_explain", "constraints": FILTERS}
    assert ro.evaluate_turn(run, case, data)[1] == "partial"                 # только автоматические ограничения
    run.answer["answer"] = "Требования противоречат друг другу, поэтому показываю варианты среднего уровня."
    assert ro.evaluate_turn(run, case, data)[1] == "full"


def test_region_cuisine_equals_explicit_list(data):
    region = ["Asian"]
    from src.cuisine_config import CUISINE_REGIONS
    explicit = sorted(CUISINE_REGIONS["Asian"]) + ["Asian"]        # регион и все его направления
    assert ro._same_cuisine(region, explicit, data) and not ro._same_cuisine(region, ["Italian"], data)


def test_method_version_recorded():
    assert ro.EVAL_METHOD_VERSION == "1.2"


def test_rescore_reproduces_stored_run(data, tmp_path):
    """Пересчет сохраненного запуска без LLM: результаты и статусы воспроизводятся."""
    from evals.real_cases import build_cases
    from evals.rescore_real import rescore
    from evals.run_real_eval import run_case
    case = next(c for c in build_cases(data) if c.id == "R07")

    def agent(text, message_history=None, approver=None):
        args = {"venue_types": ["Restaurant"], "limit": 7, "ranking_method": "B1"}
        res = tools.rank_best_venues(**args)
        from pydantic_ai.messages import ModelRequest, ModelResponse, ToolCallPart, ToolReturnPart
        from src.tracing import messages_to_steps
        msgs = [ModelResponse(parts=[ToolCallPart("rank_best_venues", args, "c1")]),
                ModelRequest(parts=[ToolReturnPart("rank_best_venues", res, "c1")])]
        venues = [{"gmap_id": r["gmap_id"], "name": r["name"], "reason": "популярность B1", "ranking_method": "B1",
                   "num_of_reviews": r["num_of_reviews"]} for r in res["ranked"]]
        answer = {"answer": "Семь самых популярных.", "venues": venues, "ranking_id": res.get("ranking_id"),
                  "data_limitations": ["Данные исторические."]}
        return answer, {"finish_reason": "completed", "steps": messages_to_steps(msgs), "llm_requests": 2,
                        "tool_calls": 1, "input_tokens": 9000, "latency_sec": 2}, msgs
    run_dir = tmp_path / "run"
    result = run_case(case, data, agent, run_dir / "repeat_1")
    result["repeat"] = 1
    (run_dir / "results.json").write_text(json.dumps({"meta": {}, "results": [result]}, ensure_ascii=False, default=str),
                                          encoding="utf-8")
    _, rescored, comparison = rescore(run_dir, data, build_cases(data))
    assert rescored[0]["status"] == result["status"] and comparison[0]["old_status"] == result["status"]
