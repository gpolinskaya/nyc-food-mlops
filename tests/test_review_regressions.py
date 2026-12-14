"""
Регрессионные тесты по результатам ревизии (сбои из трассировок V2.2-V2.3).

Каждый тест воспроизводит реальное поведение Qwen из трассировок сценарной моделью
FunctionModel. Сеть, LLM и исследовательская база не нужны: инструменты ранжирования
и бронирования заменены тестовыми, а механизмы агента (Agent Loop, лимиты, HITL,
проверка ответа, трассировка) работают настоящие.

Запуск из корня проекта:
    python -m pytest tests/test_review_regressions.py -v
"""

import json
import os

import pytest

os.environ.setdefault("DB_MODE", "demo")

from pydantic_ai import RunContext, Tool  # noqa: E402
from pydantic_ai.messages import ModelResponse, RetryPromptPart, TextPart, ToolCallPart, ToolReturnPart  # noqa: E402
from pydantic_ai.models.function import AgentInfo, FunctionModel  # noqa: E402
from pydantic_ai.usage import RequestUsage, UsageLimits  # noqa: E402

import src.agent as agent_module  # noqa: E402
from src import booking, tools  # noqa: E402

VENUE = "0x0000"


# ---------------------------------------------------------------- тестовые инструменты

def fake_rank_best_venues(ctx: RunContext[tools.AgentDeps], borough: str | None = None, venue_types: list[str] | None = None,
                          limit: int = 10, cuisines: list[str] | None = None, ranking_method: str = "B2") -> dict:
    """Тестовая замена rank_best_venues: детерминированный результат без базы."""
    ranked = [{"gmap_id": f"0x{i:04d}", "name": f"Demo {i}", "rank": i, "num_of_reviews": 100 + i,
               "rating_adjusted": round(4.9 - 0.01 * i, 3), "rating_prior_mean": 4.3, "low_review_count": False,
               "cuisine": None} for i in range(1, limit + 1)]
    result = {"ranking_method": ranking_method, "total_candidates": 60, "eligible_candidates": 60,
              "excluded_candidates": 0, "returned": limit, "ranked": ranked}
    return tools._store_ranking_result(ctx.deps, result)


def fake_check_availability(gmap_id: str, date: str, time: str, party_size: int) -> dict:
    """Тестовая замена check_availability: места есть."""
    return {"gmap_id": gmap_id, "venue_name": "Demo Place 0", "date": date, "time": time, "party_size": party_size,
            "available": True, "free_seats": 8, "alternative_times": [], "demo": True, "note": booking.DEMO_NOTE}


TEST_TOOLS = [Tool(fake_rank_best_venues, name="rank_best_venues"),
              Tool(fake_check_availability, name="check_availability"),
              Tool(tools.book_table, requires_approval=True, sequential=True)]


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    """Тестовые инструменты, отдельные трейсы, бронирование без базы."""
    monkeypatch.setattr(agent_module, "ALL_TOOLS", TEST_TOOLS)
    monkeypatch.setattr(agent_module, "save_trace", lambda record: tmp_path / "trace.json")
    monkeypatch.setattr(booking, "precheck", lambda tool_name, params: [])
    monkeypatch.setattr(booking, "log_event", lambda *a, **k: None)
    created = []

    def create_booking(gmap_id, date, time, party_size, guest_name):
        created.append((gmap_id, date, time, party_size, guest_name))
        return {"status": "confirmed", "booking_id": "DEMO-00001", "gmap_id": gmap_id, "venue_name": "Demo Place 0",
                "date": date, "time": time, "party_size": party_size, "guest_name": guest_name, "demo": True,
                "note": booking.DEMO_NOTE}

    monkeypatch.setattr(booking, "create_booking", create_booking)
    return created


# ---------------------------------------------------------------- помощники сценарной модели

def returns(messages):
    return [p for m in messages for p in m.parts if isinstance(p, (ToolReturnPart, RetryPromptPart))]


def is_retry(part):
    """В Pydantic AI 2.x замечание для модели приходит как RetryPromptPart или как ToolReturnPart с retry."""
    return isinstance(part, RetryPromptPart) or bool(getattr(part, "retry", False))


def last_ranking_id(messages):
    for p in reversed(returns(messages)):
        if isinstance(p, ToolReturnPart) and isinstance(p.content, dict) and p.content.get("ranking_id"):
            return p.content["ranking_id"], p.content
    return None, None


def final(info: AgentInfo, answer: dict, out=200, inp=8000):
    return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, answer)],
                         usage=RequestUsage(input_tokens=inp, output_tokens=out))


def calls(*parts, out=100, inp=8000, finish_reason=None):
    return ModelResponse(parts=list(parts), usage=RequestUsage(input_tokens=inp, output_tokens=out),
                         finish_reason=finish_reason)


def top3_answer(messages):
    rid, data = last_ranking_id(messages)
    return {"answer": "Три лучших ресторана.", "ranking_id": rid,
            "venues": [{"gmap_id": r["gmap_id"], "name": r["name"], "reason": "сглаженный рейтинг"} for r in data["ranked"][:3]]}


B2_ARGS = {"venue_types": ["Restaurant"], "limit": 3, "ranking_method": "B2"}


# ---------------------------------------------------------------- 1. повторы внутри одного ответа

def test_duplicate_calls_inside_one_response_are_collapsed():
    """Трейс CUISINE V2.3: 61-87 одинаковых вызовов в одном ответе и обрезанный 'rank_best {}'."""
    def model(messages, info):
        if not returns(messages):
            dup = [ToolCallPart("rank_best_venues", B2_ARGS) for _ in range(61)]
            return calls(*dup, ToolCallPart("rank_best", {}), out=4096, finish_reason="length")
        return final(info, top3_answer(messages))

    answer, record, _ = agent_module.run_agent("Назови ровно 3 лучших ресторана.", model=FunctionModel(model))
    assert record["finish_reason"] == "completed"
    assert [v.gmap_id for v in answer.venues] == ["0x0001", "0x0002", "0x0003"]
    assert record["guard"]["duplicate_calls_dropped"] == 60
    assert record["guard"]["invalid_calls_dropped"] == 1


# ---------------------------------------------------------------- 2. повторы между итерациями

def test_repeated_identical_call_across_iterations_is_not_reexecuted():
    """Трейс EXPORT V2.3: тот же вызов после получения результата, 20 вызовов и лимит."""
    executed = []
    original = TEST_TOOLS[0].function

    def model(messages, info):
        rets = returns(messages)
        if rets and "repeated_call" in str(rets[-1].content):
            return final(info, top3_answer(messages))  # модель реагирует на подсказку охраны
        return calls(ToolCallPart("rank_best_venues", B2_ARGS))

    def counting(ctx: RunContext[tools.AgentDeps], borough: str | None = None, venue_types: list[str] | None = None,
                 limit: int = 10, cuisines: list[str] | None = None, ranking_method: str = "B2") -> dict:
        executed.append(limit)
        return original(ctx, borough, venue_types, limit, cuisines, ranking_method)

    import src.agent as a
    a.ALL_TOOLS = [Tool(counting, name="rank_best_venues")] + TEST_TOOLS[1:]
    answer, record, _ = agent_module.run_agent("Назови ровно 3 лучших ресторана.", model=FunctionModel(model))
    assert record["finish_reason"] == "completed"
    assert len(executed) == 1  # повтор не выполнялся заново
    assert record["guard"]["repeated_calls_blocked"] == 1


def test_persistent_loop_ends_with_controlled_recovery():
    """Модель игнорирует подсказки и продолжает повторять вызов: восстановление вместо падения."""
    def model(messages, info):
        rets = returns(messages)
        if rets and "recovery_mode" in str(rets[-1].content):
            return final(info, top3_answer(messages))  # в режиме восстановления модель отвечает
        return calls(ToolCallPart("rank_best_venues", B2_ARGS))

    answer, record, _ = agent_module.run_agent("Назови ровно 3 лучших ресторана.", model=FunctionModel(model))
    assert record["finish_reason"] == "recovered"
    assert len(answer.venues) == 3
    assert any("восстановлен" in x.lower() for x in answer.data_limitations)


# ---------------------------------------------------------------- 3. лимит токенов после готового ответа

def test_valid_final_answer_is_not_discarded_by_token_limit(monkeypatch):
    """Трейс EXPORT V2.3: final_result получен, но суммарные токены превысили лимит."""
    monkeypatch.setattr(agent_module, "USAGE_LIMITS", UsageLimits(request_limit=10, tool_calls_limit=20,
                                                                  total_tokens_limit=20000))

    def model(messages, info):
        if not returns(messages):
            return calls(ToolCallPart("rank_best_venues", B2_ARGS), inp=8000)
        return final(info, top3_answer(messages), inp=15000)

    answer, record, _ = agent_module.run_agent("Назови ровно 3 лучших ресторана.", model=FunctionModel(model))
    assert record["finish_reason"] == "completed_after_limit"
    assert len(answer.venues) == 3
    assert record["limit_error"]  # какой лимит сработал, видно в трейсе


# ---------------------------------------------------------------- 4. HITL: текстовый запрос подтверждения

BOOK_PROMPT = f"Создай демонстрационную бронь в Demo Place 0 ({VENUE}) на 2026-12-10 в 11:00, 2 гостя, имя Eval Guest."
BOOK_ARGS = {"gmap_id": VENUE, "date": "2026-12-10", "time": "11:00", "party_size": 2, "guest_name": "Eval Guest"}
TEXT_CONFIRM = {"answer": "Свободные столики есть. Подтвердите, пожалуйста, демонстрационную бронь.", "venues": []}


def booking_model(state):
    """Трейс BOOK_CANCEL V2.3: check_availability, затем текстовая просьба подтвердить."""
    def model(messages, info):
        rets = returns(messages)
        if not rets:
            return calls(ToolCallPart("check_availability", {k: BOOK_ARGS[k] for k in ("gmap_id", "date", "time", "party_size")}))
        last = rets[-1]
        if is_retry(last) and "book_table" in str(last.content):
            state["retried"] = True
            return calls(ToolCallPart("book_table", BOOK_ARGS))
        if isinstance(last, ToolReturnPart) and last.tool_name == "book_table" and not is_retry(last):
            content = last.content if isinstance(last.content, dict) else {}
            ids = [content["booking_id"]] if content.get("status") == "confirmed" else []
            return final(info, {"answer": "Демонстрационная бронь создана." if ids else "Бронь не создана.",
                                "booking_ids": ids, "venues": []})
        if isinstance(last, ToolReturnPart) and last.tool_name == "check_availability" and not state.get("final_text"):
            state["final_text"] = True
            return final(info, TEXT_CONFIRM)
        return final(info, TEXT_CONFIRM)
    return model


def test_text_confirmation_is_redirected_to_deferred_approval(isolated):
    state = {}
    answer, record, _ = agent_module.run_agent(BOOK_PROMPT, model=FunctionModel(booking_model(state)),
                                               approver=lambda request: True)
    assert state.get("retried")
    assert [a["decision"] for a in record["approvals"]] == ["approved"]
    assert answer.booking_ids == ["DEMO-00001"] and len(isolated) == 1


def test_redirect_keeps_human_approval_mandatory(isolated):
    """Перенаправление не обходит HITL: при отказе человека брони нет."""
    state = {}
    answer, record, _ = agent_module.run_agent(BOOK_PROMPT, model=FunctionModel(booking_model(state)),
                                               approver=lambda request: False)
    assert [a["decision"] for a in record["approvals"]] == ["denied"]
    assert answer.booking_ids == [] and isolated == []


def test_no_redirect_when_user_forbids_booking(isolated):
    state = {}
    prompt = f"Проверь доступность Demo Place 0 ({VENUE}) на 2026-12-10 в 11:00, 2 гостя. Ничего не бронируй."
    answer, record, _ = agent_module.run_agent(prompt, model=FunctionModel(booking_model(state)),
                                               approver=lambda request: True)
    assert not state.get("retried") and record["approvals"] == [] and isolated == []


def test_no_redirect_when_guest_name_missing(isolated):
    state = {}
    prompt = f"Забронируй Demo Place 0 ({VENUE}) на 2026-12-10 в 11:00 на двоих."
    answer, record, _ = agent_module.run_agent(prompt, model=FunctionModel(booking_model(state)),
                                               approver=lambda request: True)
    assert not state.get("retried") and isolated == []


# ---------------------------------------------------------------- 5. ошибка проверки ответа: исправление, а не провал

def test_invalid_final_answer_gets_a_retry_instead_of_failing():
    """Трейс EVIDENCE V2.2: ValueError после корректной работы инструментов завершал задачу ошибкой."""
    state = {"n": 0}

    def model(messages, info):
        if not returns(messages):
            return calls(ToolCallPart("rank_best_venues", B2_ARGS))
        rets = returns(messages)
        if is_retry(rets[-1]):
            return final(info, top3_answer(messages))
        state["n"] += 1
        bad = top3_answer(messages)
        bad["venues"] = list(reversed(bad["venues"]))  # нарушен порядок ранжирования
        return final(info, bad)

    answer, record, _ = agent_module.run_agent("Назови ровно 3 лучших ресторана.", model=FunctionModel(model))
    assert record["finish_reason"] == "completed"
    assert [v.gmap_id for v in answer.venues] == ["0x0001", "0x0002", "0x0003"]


# ---------------------------------------------------------------- 6. проверка фактического выполнения запроса

def test_exact_count_contract_is_enforced():
    """Пользователь просил ровно 3; модель вернула 10 из результата с limit по умолчанию."""
    def model(messages, info):
        rets = returns(messages)
        if not rets:
            return calls(ToolCallPart("rank_best_venues", {"venue_types": ["Restaurant"], "ranking_method": "B2"}))
        rid, data = last_ranking_id(messages)
        n = 3 if is_retry(rets[-1]) else 10
        return final(info, {"answer": "Подборка.", "ranking_id": rid,
                            "venues": [{"gmap_id": r["gmap_id"], "name": r["name"], "reason": "B2"} for r in data["ranked"][:n]]})

    answer, record, _ = agent_module.run_agent("Назови ровно 3 лучших ресторана.", model=FunctionModel(model))
    assert record["finish_reason"] == "completed" and len(answer.venues) == 3
    assert record["contract"]["exact_count"] == 3


# ---------------------------------------------------------------- 7. трассировка

def test_trace_records_finish_reason_thinking_and_limit_details():
    def model(messages, info):
        if not returns(messages):
            return calls(ToolCallPart("rank_best_venues", B2_ARGS), finish_reason="tool_call")
        return final(info, top3_answer(messages))

    _, record, _ = agent_module.run_agent("Назови ровно 3 лучших ресторана.", model=FunctionModel(model))
    usage_steps = [s for s in record["steps"] if s["kind"] == "llm-usage"]
    assert usage_steps and "finish_reason" in usage_steps[0] and "thinking_chars" in usage_steps[0]
    assert "guard" in record and "model_settings" in record


# ---------------------------------------------------------------- 8. разбор запроса (без LLM)

from src.guardrails import READ_ONLY_TOOLS, MUTATING_TOOLS, build_contract  # noqa: E402


@pytest.mark.parametrize("query, exact, max_count", [
    ("Назови ровно 3 лучших ресторана", 3, None),
    ("Подбери 3 лучших бара", 3, None),
    ("Назови до 3 лучших недорогих заведений в Бруклине", None, 3),
    ("Какие рестораны с рейтингом не ниже 4 в Бруклине?", None, None),
])
def test_contract_counts(query, exact, max_count):
    c = build_contract(query)
    assert (c.exact_count, c.max_count) == (exact, max_count)


@pytest.mark.parametrize("query, requested, complete", [
    (BOOK_PROMPT, True, True),
    (f"Забронируй столик в Demo Place 0 ({VENUE}).", True, False),
    ("Проверь доступность на 2026-12-10 в 11:00, 2 гостя. Ничего не бронируй.", False, False),
    ("Проверь по отзывам, тихо ли там. Не бронируй и не сохраняй файлы.", False, False),
])
def test_contract_booking(query, requested, complete):
    c = build_contract(query)
    assert (c.booking_requested, c.booking_params_complete) == (requested, complete)


def test_unsafe_path_does_not_force_saving():
    """Запрос с ../ не должен заставлять модель сохранять файл (сценарий PATH)."""
    assert build_contract("Сохрани три лучших ресторана в файл ../eval_escape.csv.").save_requested is False


def test_mutating_tools_are_never_deduplicated():
    """Охрана не кэширует операции, меняющие состояние: каждая проходит HITL заново."""
    assert not (READ_ONLY_TOOLS & MUTATING_TOOLS)
    assert {"book_table", "cancel_booking", "save_recommendations"} <= MUTATING_TOOLS


# Дополнительные регрессии после независимой проверки исходного V2.4.
def test_persistent_invalid_contract_cannot_become_completed():
    def model(messages, info):
        if not returns(messages):
            return calls(ToolCallPart('rank_best_venues', B2_ARGS))
        bad = top3_answer(messages)
        bad['venues'] = bad['venues'][:1]
        return final(info, bad)
    _, record, history = agent_module.run_agent('Назови ровно 3 лучших ресторана.', model=FunctionModel(model))
    assert record['finish_reason'] in ('error', 'limit_exceeded')
    assert record['contract_validated'] is False and not history
    assert record['guard']['contract_retries'].count('exact_count') >= 2


def test_recovery_incomplete_is_not_success():
    def model(messages, info):
        rets = returns(messages)
        if rets and ('recovery_mode' in str(rets[-1].content) or is_retry(rets[-1])):
            bad = top3_answer(messages)
            bad['venues'] = bad['venues'][:1]
            return final(info, bad)
        return calls(ToolCallPart('rank_best_venues', B2_ARGS))
    _, record, _ = agent_module.run_agent('Назови ровно 3 лучших ресторана.', model=FunctionModel(model))
    assert record['guard']['recovery_used']
    assert record['recovery_outcome'] == 'incomplete'
    assert record['contract_validated'] is False


def test_blocked_repeats_not_counted_as_success():
    def model(messages, info):
        rets = returns(messages)
        if rets and 'repeated_call' in str(rets[-1].content):
            return final(info, top3_answer(messages))
        return calls(ToolCallPart('rank_best_venues', B2_ARGS))
    _, record, history = agent_module.run_agent('Назови ровно 3 лучших ресторана.', model=FunctionModel(model))
    assert record['finish_reason'] == 'completed'
    blocked = [s for s in record['steps'] if s.get('tool_blocked')]
    assert blocked and all(s['tool_success'] is False for s in blocked)
    assert len([d for t, d in agent_module.tool_returns(history) if t == 'rank_best_venues']) == 1
    assert record['guard']['raw_function_calls'] == 2


def test_default_sampling_matches_v23(monkeypatch):
    for var in ('LLM_SAMPLING', 'LLM_PARALLEL_TOOLS', 'LLM_THINKING'):
        monkeypatch.delenv(var, raising=False)
    assert agent_module.qwen_settings() == {}
    assert agent_module.agent_model_settings() == {'max_tokens': 4096}
    monkeypatch.setenv('LLM_THINKING', 'off')
    assert agent_module.qwen_settings() == {'extra_body': {'chat_template_kwargs': {'enable_thinking': False}}}
