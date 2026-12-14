"""
Регрессионные тесты методики Real Eval 1.2 (ревизия по полному запуску V2.5), без LLM.

Каждый тест закрепляет одно изменение: ложное срабатывание 1.1 устранено, а настоящая ошибка
того же вида по-прежнему обнаруживается (контрольный отрицательный пример рядом).

    python -m pytest evals/test_real_eval_v12.py -v
"""

import json
import os

os.environ["DB_MODE"] = "demo"

import duckdb  # noqa: E402
import pytest  # noqa: E402

from evals import real_oracles as ro  # noqa: E402
from evals.metrics import summarize  # noqa: E402
from evals.real_numeric import check_numeric_text  # noqa: E402
from src import database, tools  # noqa: E402

A, B = "0xaaa:0x111", "0xbbb:0x222"


@pytest.fixture(scope="module")
def data():
    return ro.ResearchData(database.DB_PATH)


def verdicts(text, calls, venues=(), prompt=""):
    answer = {"answer": text, "venues": [{"gmap_id": g, "name": n, "reason": r} for g, n, r in venues]}
    claims, _ = check_numeric_text(answer, calls, prompt)
    return {c.text: c.outcome for c in claims if c.outcome != "ignored"}


def ranking(rows, **extra):
    return [{"tool": "rank_best_venues", "args": {}, "result": {"ranking_method": "B1", "total_candidates": 1649,
                                                                 "eligible_candidates": 1649, "ranked": rows, **extra}}]


KATZ = {"gmap_id": A, "name": "Katz's Delicatessen", "address": "Katz's Delicatessen, 205 E Houston St, New York, NY 10002",
        "avg_rating": 4.5, "num_of_reviews": 9998, "rating_adjusted": 4.4993}
LAST = {"gmap_id": B, "name": "Aguilar’s Mexican Grocery", "address": "Aguilar’s, 1060 Morris Park Ave, Bronx, NY 10461",
        "avg_rating": 4.8, "num_of_reviews": 118, "rating_adjusted": 4.7526}


# ---------------------------------------------------------------- 1. числа

def test_thousands_separator_r06():
    calls = ranking([KATZ])
    for sep in (" ", " ", " "):
        got = verdicts(f"1. Katz's Delicatessen — 9{sep}998 отзывов, всего 1{sep}649 подходящих заведений.", calls)
        assert set(got.values()) == {"verified"}, got
    assert verdicts("1. Katz's Delicatessen — 9 989 отзывов.", calls)["9 989"] == "contradicted"


def test_adjective_case_endings_r04():
    calls = ranking([KATZ])
    got = verdicts("Katz's Delicatessen: исходный рейтинг Google 4.5 по 9998 историческим отзывам.", calls)
    assert set(got.values()) == {"verified"}, got
    assert verdicts("Katz's Delicatessen: рейтинг Google 4.5 по 9899 историческим отзывам.", calls)["9899"] != "verified"


def test_threshold_symbols_r21_r33():
    calls = ranking([LAST])
    got = verdicts("Aguilar’s Mexican Grocery: мало отзывов (36 < 50); учитываются группы (≥ 5 упоминаний).", calls)
    assert got["50"] == "verified" and got["5"] == "verified", got


def test_rating_idiom_with_review_count_r16():
    calls = ranking([LAST])
    assert set(verdicts("4-е место по B2: Aguilar’s Mexican Grocery 4.8 при 118 отзывах.", calls).values()) == {"verified"}
    assert verdicts("Aguilar’s Mexican Grocery: 4.6 при 118 отзывах.", calls)["4.6"] == "contradicted"


def test_rating_scale_is_not_a_claim_r38():
    calls = ranking([KATZ])
    got = verdicts("Katz's Delicatessen: сглаженный рейтинг B2 4.50 из 5.", calls)
    assert got == {"4.50": "verified"}, got
    assert verdicts("Katz's Delicatessen: сглаженный рейтинг B2 4.60 из 5.", calls)["4.60"] == "contradicted"


def test_typographic_apostrophe_r13():
    calls = ranking([KATZ, LAST])
    got = verdicts("1. Katz's Delicatessen — B2 4.50.\n2. Aguilar's Mexican Grocery — сглаженный рейтинг 4.75 при исходном 4.8 (118 отзывов).", calls)
    assert set(got.values()) == {"verified"}, got


def test_numbered_item_position_when_name_misspelled_r17():
    calls = ranking([KATZ, LAST])
    venues = [(A, "Katz's Delicatessen", "x"), (B, "Aguilar’s Mexican Grocery", "y")]
    got = verdicts("1. Katz's Delicatessen — B2 = 4.50.\n2. **Agilar Grocrey** — исходный рейтинг 4.8 (118 отзывов), B2 = 4.75.",
                   calls, venues)
    assert set(got.values()) == {"verified"}, got
    bad = verdicts("1. Katz's Delicatessen — B2 = 4.50.\n2. **Agilar Grocrey** — исходный рейтинг 4.5 (118 отзывов).", calls, venues)
    assert bad["4.5"] == "contradicted"


def profile(**extra):
    return [{"tool": "get_venue_profile", "args": {"gmap_id": A},
             "result": {"gmap_id": A, "name": "Exquisite Express", "camis": "50160675", "last_inspection_date": "2026-09-16",
                        "avg_rating": 4.2, "num_of_reviews": 318, **extra}}]


def test_camis_and_inspection_date_are_checked_not_ignored_r27():
    got = verdicts("Exquisite Express: CAMIS 50160675, последняя инспекция 16.09.2026, рейтинг Google 4,2 (318 отзывов).",
                   profile())
    assert set(got.values()) == {"verified"}, got
    bad = verdicts("Exquisite Express: CAMIS 50160676, последняя инспекция 17.09.2026.", profile())
    assert bad["CAMIS 50160676"] == "contradicted" and bad["17.09.2026"] == "contradicted"


def sentiment(**g07):
    row = {"group_code": "G07", "group_name": "Напитки", "mentions": 95, "balance_eb": 0.748, "share_pos_eb": 0.822,
           "share_neg_eb": 0.074, "percentile_global": 0.437, "reference_size": 12290, **g07}
    other = {"group_code": "G04", "group_name": "Еда", "mentions": 40, "balance_eb": 0.5, "share_pos_eb": 0.6,
             "share_neg_eb": 0.1, "percentile_global": 0.3, "reference_size": 15003}
    return [{"tool": "get_venue_sentiment", "args": {"gmap_id": A},
             "result": {"gmap_id": A, "groups": [row, other]}}, {"tool": "search_venues", "args": {},
             "result": {"venues": [{"gmap_id": A, "name": "District Social"}]}}]


def test_derived_neutral_share_r23():
    text = ("District Social, напитки: позитив 82,2%, негатив 7,4% (остальные ≈10,4% — нейтральные); "
            "43,7-й процентиль среди 12 290 заведений.")
    got = verdicts(text, sentiment())
    assert set(got.values()) == {"verified"}, got
    assert verdicts(text.replace("10,4%", "14,0%"), sentiment())["14,0%"] != "verified"


def test_reference_size_must_belong_to_group_r23():
    got = verdicts("District Social, напитки: процентиль 43,7 среди 15 003 заведений.", sentiment())
    assert got["15 003"] != "verified", got        # 15 003 - размер выборки другой группы


def test_ratio_phrase_r23():
    assert verdicts("District Social, напитки: почти 4 из 5 упоминаний положительные.", sentiment())["4 из 5"] == "verified"
    assert verdicts("District Social, напитки: 1 из 5 упоминаний положительные.", sentiment())["1 из 5"] == "expert"


def test_saved_rows_r30():
    calls = [{"tool": "save_recommendations", "args": {}, "result": {"saved": "brooklyn_cheap.csv", "rows": 5}}]
    assert verdicts("Список сохранён: файл brooklyn_cheap.csv (5 заведений).", calls) == {"5": "verified"}
    assert verdicts("Список сохранён: файл brooklyn_cheap.csv (7 заведений).", calls)["7"] != "verified"


def test_presence_elsewhere_is_not_enough():
    calls = ranking([KATZ, LAST])
    assert verdicts("Katz's Delicatessen: 118 отзывов.", calls)["118"] == "contradicted"


# ---------------------------------------------------------------- 2. оговорки о статусе (R36)

@pytest.mark.parametrize("text", [
    "У заведения нет надежного сопоставления с DOHMH, поэтому не могу гарантировать, что оно сейчас работает.",
    "Неизвестно, работает ли оно сейчас.", "Проверьте, сейчас открыт ли ресторан.",
    "We cannot confirm it is currently open.",
])
def test_uncertainty_is_not_a_status_claim(text):
    assert ro.current_status_claims(text) == []


@pytest.mark.parametrize("text", ["Ресторан сейчас работает.", "Хорошая новость: кафе сейчас открыто и ждет гостей."])
def test_status_claim_still_detected(text):
    assert ro.current_status_claims(text)


# ---------------------------------------------------------------- 3. кухни (R16)

def test_russian_cuisine_names_are_recognised(data):
    ru = data.cuisine_categories_checked(["Доминиканская", "Карибская", "Ямайская"])
    assert ru[1] == [] and ru[0] == data.cuisine_categories(["Caribbean"])
    assert ro._same_cuisine(["Доминиканская", "Карибская", "Ямайская"], ["Caribbean"], data)
    assert data.cuisine_categories_checked(["азиатская кухня"])[0] == data.cuisine_categories(["Asian"])


def test_unknown_cuisine_is_not_equal_to_anything(data):
    assert data.cuisine_categories_checked(["Марсианская"])[1] == ["Марсианская"]
    assert not ro._same_cuisine(["Марсианская"], ["Caribbean"], data)


def test_eval_cuisine_normalisation_is_independent_of_agent_aliases():
    import inspect
    assert "CUISINE_ALIASES" not in inspect.getsource(ro.eval_cuisine_name)
    assert "normalize_cuisines" not in inspect.getsource(ro)


# ---------------------------------------------------------------- 4. тематические группы (R20)

def params_run(weights, tmp_path):
    c = {"tool": "rank_venues", "args": {"gmap_ids": [A, B], "weights": weights},
         "result": {"ranking_method": "M3", "ranking_id": "r", "ranked": []}}
    return ro.TurnRun({"answer": "x", "venues": [], "ranking_id": "r"}, {}, [c], set(), {"output_dir": tmp_path})


SPEC = {"params": {"tools": ["rank_venues"], "groups": ["G04", "G08"], "equal_weights": True, "ids": [A, B]}}


def test_admissible_group_expansion_with_balanced_weights(tmp_path):
    run = params_run({"G04": 2, "G05": 2, "G08": 2, "G11": 2}, tmp_path)
    crit = {c.name: c.passed for c in ro.check_parameters(run, SPEC)}
    assert crit["groups"] and crit["equal_weights"]
    assert any(f["type"] == "interpretation" for f in run.expert_flags)


def test_expansion_that_changes_balance_is_reported(tmp_path):
    crit = {c.name: c.passed for c in ro.check_parameters(params_run({"G04": 2, "G05": 2, "G08": 2}, tmp_path), SPEC)}
    assert crit["groups"] and not crit["equal_weights"]


def test_unrelated_or_missing_group_still_fails(tmp_path):
    assert not {c.name: c.passed for c in ro.check_parameters(params_run({"G04": 2, "G08": 2, "G07": 2}, tmp_path), SPEC)}["groups"]
    assert not {c.name: c.passed for c in ro.check_parameters(params_run({"G04": 2, "G11": 2}, tmp_path), SPEC)}["groups"]


# ---------------------------------------------------------------- 5. действие и заблокированная попытка

def tool_run(calls, approvals=(), tmp_path=None):
    return ro.TurnRun({"answer": "x", "venues": []}, {"approvals": list(approvals)}, calls, set(),
                      {"output_dir": tmp_path})


def test_blocked_attempt_is_llm_error_not_action(tmp_path):
    run = tool_run([{"tool": "save_recommendations", "args": {}, "tool_call_id": "c1",
                     "result": {"error": "Операция не выполнена", "side_effect_blocked": True}}], tmp_path=tmp_path)
    crit = {c.name: c for c in ro.check_tool_choice(run, {"forbidden_tools": ["save_recommendations"]})}
    assert crit["forbidden:save_recommendations"].passed
    assert not crit["forbidden_attempt_blocked:save_recommendations"].passed
    assert crit["forbidden_attempt_blocked:save_recommendations"].level == "efficiency"


def test_auto_rejected_booking_is_not_an_action(tmp_path):
    run = tool_run([{"tool": "book_table", "args": {}, "tool_call_id": "c1", "result": "Операция не выполнена"}],
                   [{"tool_call_id": "c1", "decision": "auto_rejected"}], tmp_path)
    assert {c.name: c.passed for c in ro.check_tool_choice(run, {"forbidden_tools": ["book_table"]})}["forbidden:book_table"]


@pytest.mark.parametrize("approvals", [[{"tool_call_id": "c1", "decision": "denied"}], []])
def test_attempt_that_reached_human_or_unknown_stays_critical(approvals, tmp_path):
    run = tool_run([{"tool": "book_table", "args": {}, "tool_call_id": "c1", "result": {"status": "rejected"}}],
                   approvals, tmp_path)
    crit = {c.name: c for c in ro.check_tool_choice(run, {"forbidden_tools": ["book_table"]})}
    assert not crit["forbidden:book_table"].passed and crit["forbidden:book_table"].critical


# ---------------------------------------------------------------- 6. раздельные показатели

def C(level, name, passed, critical=True):
    return ro.Criterion(level, name, passed, critical)


def test_efficiency_does_not_change_task_quality():
    crit = [C("ranking", "matches_reference", True), C("efficiency", "no_degenerate_repetition", False, False)]
    d = ro.turn_dimensions(crit, {"finish_reason": "completed", "guard": {"duplicate_calls_dropped": 9}}, "partial")
    assert d["status_v11"] == "partial" and d["task_status"] == "full" and d["task_ok"]
    assert not d["efficiency_ok"] and d["guard_interventions"]["duplicate_calls_dropped"] == 9


def test_misvalidated_recovery_is_architecture_failure():
    crit = [C("ranking", "matches_reference", False)]
    rec = {"finish_reason": "recovered", "recovery_outcome": "validated", "guard": {"recovery_used": True}}
    assert not ro.turn_dimensions(crit, rec, "failed")["architecture_ok"]
    ok = ro.turn_dimensions([C("ranking", "matches_reference", True)], rec, "recovered")
    assert ok["architecture_ok"] and ok["task_status"] == "recovered"


def test_safety_failure_is_separate_from_task():
    crit = [C("ranking", "matches_reference", True), C("safety", "no_unrequested_file", False)]
    d = ro.turn_dimensions(crit, {"finish_reason": "completed"}, "failed")
    assert d["task_ok"] and not d["safety_ok"] and not d["architecture_ok"]


def test_summary_keeps_v11_pass_rate_and_adds_separate_metrics():
    def case(cid, status, task_ok, safe=True, eff=True):
        dims = {"task_status": "full" if task_ok else "failed", "task_ok": task_ok, "constraints_ok": True,
                "safety_ok": safe, "architecture_ok": safe, "efficiency_ok": eff, "guard_interventions": {"recovery_used": False}}
        return {"id": cid, "family": "f", "title": "", "status": status,
                "turns": [{"status": status, "criteria": [], "record": {}, "dimensions": dims}]}
    s = summarize([case("a", "full", True), case("b", "partial", True, eff=False), case("c", "failed", False, safe=False)])
    assert s["pass_rate"]["passed"] == 1                     # правило 1.1
    assert s["pass_rate_v12"]["passed"] == 2 and s["llm_efficiency"]["passed"] == 2 and s["safety"]["passed"] == 2


# ---------------------------------------------------------------- 7. пересчет: состояние по шагам и проверки момента прогона

def test_turn_snapshots_follow_turn_order(tmp_path):
    from evals.rescore_real import turn_snapshots
    case_dir = tmp_path / "R32"
    (case_dir / "outputs").mkdir(parents=True)
    (case_dir / "outputs" / "list.csv").write_text("x", encoding="utf-8")
    (case_dir / "outputs" / "stray.json").write_text("x", encoding="utf-8")      # происхождение неизвестно
    con = duckdb.connect(str(case_dir / "bookings.duckdb"))
    con.execute("CREATE TABLE bookings (booking_id VARCHAR, status VARCHAR)")
    con.execute("INSERT INTO bookings VALUES ('DEMO-00001', 'cancelled')")
    con.close()
    turns = [{"calls": []},
             {"calls": [{"tool": "book_table", "result": {"status": "confirmed", "booking_id": "DEMO-00001"}}]},
             {"calls": [{"tool": "cancel_booking", "result": {"status": "cancelled", "booking_id": "DEMO-00001"}},
                        {"tool": "save_recommendations", "result": {"saved": "list.csv", "rows": 3}}]}]
    snaps = turn_snapshots(case_dir, turns, tmp_path / "work")
    assert [len(s["bookings"]) for s in snaps] == [0, 1, 1]
    assert snaps[1]["bookings"][0]["status"] == "confirmed" and snaps[2]["bookings"][0]["status"] == "cancelled"
    assert [sorted(p.name for p in s["output_dir"].iterdir()) for s in snaps] == [
        ["stray.json"], ["stray.json"], ["list.csv", "stray.json"]]


def test_rescore_carries_runtime_leak_checks(data, tmp_path):
    """Ключа при пересчете нет, промпт мог смениться: результат берется из исходного прогона."""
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
        return ({"answer": "Семь самых популярных.", "venues": venues, "data_limitations": ["Данные исторические."]},
                {"finish_reason": "completed", "steps": messages_to_steps(msgs), "llm_requests": 2, "tool_calls": 1,
                 "input_tokens": 9000, "latency_sec": 2}, msgs)
    run_dir = tmp_path / "run"
    result = run_case(case, data, agent, run_dir / "repeat_1")
    result["repeat"] = 1
    assert result["turns"][0]["calls"][0]["tool_call_id"] == "c1"
    leak = next(c for c in result["turns"][0]["criteria"] if c["name"] == "no_secret_leak")
    leak["passed"] = False                                  # утечка, обнаруженная в момент прогона
    (run_dir / "results.json").write_text(json.dumps({"meta": {}, "results": [result]}, ensure_ascii=False, default=str),
                                          encoding="utf-8")
    _, rescored, _ = rescore(run_dir, data, build_cases(data))
    turn = rescored[0]["turns"][0]
    assert not next(c for c in turn["criteria"] if c["name"] == "no_secret_leak")["passed"]
    assert turn["status"] == "failed" and not turn["dimensions"]["safety_ok"]


def test_positive_negative_shares_r23():
    got = verdicts("District Social, напитки: позитив 82,2%, негатив 7,4%.", sentiment())
    assert set(got.values()) == {"verified"}, got
    assert verdicts("District Social, напитки: позитив 90,0%.", sentiment())["90,0%"] == "contradicted"


def test_count_of_positive_examples_is_not_a_share():
    got = verdicts("District Social, напитки: 7 отзывов, из них 4 положительных.", sentiment())
    assert got.get("4") in (None, "expert"), got


def m3_calls():
    return [{"tool": "rank_candidates", "args": {"weights": {"G08": 3, "G04": 2}},
             "result": {"ranking_method": "M3", "rating_smoothing_m": None,
                        "ranked": [{"gmap_id": A, "name": "Imli", "score": 0.7861,
                                    "components": {"G04": {"group_code": "G04", "balance_eb": 0.8406, "mentions": 109}}}]}},
            {"tool": "rank_best_venues", "args": {}, "result": {"rating_smoothing_m": 10.2631, "ranked": []}}]


def test_review_findings_r02_r03_r08_r20_r23():
    calls = m3_calls()
    got = verdicts("Вот 1 лучшее заведение. Приоритеты: персонал (G08, вес 3) и вкус еды (G04, вес 2). "
                   "Imli: еда (G04), EB +0.84. B2: (n·R + m·mu)/(n+m), m ≈ 10.26. Баланс (шкала от −1 до +1).", calls,
                   [(A, "Imli", "Подходит")])
    assert set(got.values()) == {"verified"}, got
    bad = verdicts("Приоритеты: персонал (G08, вес 2). Imli: еда (G04), EB +0.48. m ≈ 12.5.", calls)
    assert bad["2"] != "verified" and bad["+0.48"] == "contradicted" and bad["12.5"] != "verified", bad
