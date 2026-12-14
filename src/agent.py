"""
Сам агент (версия V2.6: B1/B2/M3, проверка ответа внутри цикла, охрана от зацикливания,
разграничение просьбы пользователя и недоверенного текста).

Pydantic AI берет на себя Agent Loop: модель выбирает инструмент, Python его выполняет,
результат возвращается модели, и так до итогового ответа в формате AgentAnswer.

Human-in-the-loop: инструменты book_table и cancel_booking помечены requires_approval.
Когда модель их вызывает, Pydantic AI не выполняет вызов, а останавливает запуск и
возвращает запрос на подтверждение (DeferredToolRequests). run_agent показывает параметры
пользователю через функцию approver и продолжает запуск с его решением.

Что изменено в V2.4 (по трассировкам V2.2-V2.3, подробнее в src/guardrails.py):
- одинаковые вызовы в одном ответе модели схлопываются, повторы между шагами не выполняются;
- при упорном зацикливании агент отвечает по уже полученным данным (finish_reason "recovered");
- проверка итогового ответа работает внутри цикла: ошибка возвращается модели на исправление;
- проверяется выполнение запроса (число заведений, бронь, сохранение), а не слова модели;
- готовый итоговый ответ не теряется, если лимит токенов сработал после него.

Что изменено в V2.6 (по полному Real Eval V2.5, подробнее в src/user_intent.py):
- операции с побочным эффектом (сохранение, бронь, отмена) выполняются только по прямой просьбе
  пользователя в его собственном тексте; инструкции внутри цитат, отзывов и пересланных сообщений
  не являются просьбой (R37). Бронь и отмена без такой просьбы отклоняются до карточки подтверждения;
- контракт считает число рекомендаций и словами ("пять ресторанов"), поэтому восстановленный после
  зацикливания ответ не получает статус выполненного, если в нем не первые N результатов ранжирования (R14);
- исправленный после ошибки вызов не может молча потерять обязательные фильтры (R14).
"""

import os
import time
from copy import deepcopy

from dotenv import load_dotenv
from pydantic_ai import Agent, DeferredToolRequests, DeferredToolResults, ModelRetry, ToolDenied, capture_run_messages
from pydantic_ai.messages import ModelRequest, ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai.usage import RunUsage
from pydantic_ai.exceptions import UsageLimitExceeded

load_dotenv()
from . import booking
from .database import DB_MODE, query

from .guardrails import GuardStats, LoopGuardToolset, RepetitionGuardModel, RunGuard, build_contract, check_contract
from .limits import (MAX_OUTPUT_TOKENS, MAX_TOOL_RETRIES, MAX_OUTPUT_RETRIES, USAGE_LIMITS, MAX_APPROVAL_ROUNDS,
                     MAX_APPROVAL_CALLS)
from .ranking_config import LOW_REVIEW_COUNT_THRESHOLD
from .prompts import PROMPT_VERSION, SYSTEM_PROMPT
from .schemas import AgentAnswer
from .tools import ALL_TOOLS, AgentDeps, operation_params
from .user_intent import TOOL_OPERATION, analyze, blocked_operation_message, dialog_turns
from .tracing import messages_to_steps, save_trace

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")  # убрать рекламную заставку библиотеки

# Модель задается в .env.
# Вариант 1, свой сервер в формате OpenAI: LLM_BASE_URL, LLM_API_KEY и LLM_MODEL.
# Вариант 2, облачный провайдер: MODEL=openai:gpt-4.1-mini или MODEL=anthropic:claude-sonnet-4-5
MODEL = os.getenv("MODEL", "openai:gpt-4.1-mini")


def default_model():
    base_url = os.getenv("LLM_BASE_URL")
    if base_url:
        from pydantic_ai.models.openai import OpenAIChatModel
        from pydantic_ai.providers.openai import OpenAIProvider
        provider = OpenAIProvider(base_url=base_url, api_key=os.getenv("LLM_API_KEY"))
        return OpenAIChatModel(os.getenv("LLM_MODEL", "qwen3.6-27b"), provider=provider,
                               settings=qwen_settings() or None)
    return MODEL


# Рекомендованные параметры генерации Qwen3.6 (карточка модели). Сервер vLLM по умолчанию
# берет параметры из generation_config модели, но в трейсах V2.3 они не фиксировались.
QWEN_SAMPLING = {
    "thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0},
    "no_thinking": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5},
}


def qwen_settings():
    """Параметры для локального Qwen. Режим и профиль задаются в .env:
    LLM_THINKING=on|off, LLM_SAMPLING=qwen|server, LLM_PRESENCE_PENALTY=число (для абляции)."""
    thinking = os.getenv("LLM_THINKING", "on").lower() != "off"
    # По умолчанию точное поведение V2.3: параметры генерации выбирает сервер.
    if os.getenv("LLM_SAMPLING", "server").lower() == "server":
        return {} if thinking else {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
    kwargs = {"enable_thinking": thinking}
    if thinking and os.getenv("LLM_PRESERVE_THINKING", "on").lower() != "off":
        kwargs["preserve_thinking"] = True  # рекомендация Qwen для агентных сценариев
    settings = {"extra_body": {"chat_template_kwargs": kwargs}}
    if os.getenv("LLM_SAMPLING", "server").lower() == "qwen":
        profile = dict(QWEN_SAMPLING["thinking" if thinking else "no_thinking"])
        if os.getenv("LLM_PRESENCE_PENALTY"):
            profile["presence_penalty"] = float(os.getenv("LLM_PRESENCE_PENALTY"))
        settings["extra_body"]["top_k"] = profile.pop("top_k")  # top_k нет в стандарте OpenAI
        settings.update(profile)
    return settings


def agent_model_settings():
    """Общие настройки запроса к модели, которые попадают в трейс."""
    settings = {"max_tokens": MAX_OUTPUT_TOKENS}
    if os.getenv("LLM_PARALLEL_TOOLS", "on").lower() == "off":
        # Один вызов инструмента на ответ: в трейсах параллельные вызовы были только повторами.
        settings["parallel_tool_calls"] = False
    return settings


def build_agent(model=None, guard=None, contract=None, history_len=0):
    """guard - охрана текущего запроса, contract - что пользователь явно просил,
    history_len - число сообщений прошлых запросов (они не входят в текущую проверку)."""
    guard = guard or RunGuard()
    agent = Agent(RepetitionGuardModel(model or default_model(), guard),
                  output_type=[AgentAnswer, DeferredToolRequests],
                  deps_type=AgentDeps,
                  instructions=SYSTEM_PROMPT,
                  toolsets=[LoopGuardToolset(FunctionToolset(ALL_TOOLS), guard)],
                  model_settings=agent_model_settings(),
                  retries={"tools": MAX_TOOL_RETRIES, "output": MAX_OUTPUT_RETRIES})

    @agent.output_validator
    def check_answer(ctx, output):
        """Проверка внутри Agent Loop: при ошибке модель получает замечание и исправляет ответ."""
        if isinstance(output, DeferredToolRequests):
            return output
        current = ctx.messages[history_len:]
        try:
            answer = validate_answer(output.model_copy(deep=True), ctx.deps, ctx.messages, current)
        except ValueError as e:
            guard.stats.contract_retries.append("validation: " + str(e))
            raise ModelRetry(f"Итоговый ответ не прошел проверку: {e}. Исправьте его строго по результатам "
                             "инструментов (состав и порядок ranked, идентификаторы gmap_id).")
        if contract is not None:
            ranking = ctx.deps.ranking_results.get(answer.ranking_id) if answer.ranking_id else None
            note = check_contract(contract, answer, ranking, current, guard.stats)
            if note and guard.loop.recovery_mode:
                # V2.6 (R14): инструменты отключены, исправить выборку нельзя. Требование "первые N"
                # подтолкнуло бы модель нарушить условие пользователя, поэтому ответ принимается,
                # но помечается как невыполненный (recovery_outcome="incomplete") с пояснением.
                guard.stats.recovery_unmet.append(guard.stats.contract_retries[-1])
                return answer
            if note:
                raise ModelRetry(note)
        return answer

    return agent

UNMET_TEXT = {"exact_count": "число заведений или первые N результатов ранжирования",
              "max_count": "максимальное число заведений", "booking": "бронирование", "save": "сохранение файла"}


def deny_all(request):
    """Без явного согласия человека операция не выполняется."""
    return False


def tool_returns(messages):
    """Только фактические ответы инструментов, не текст и не аргументы модели."""
    for msg in messages:
        for part in msg.parts:
            if part.part_kind == "tool-return" and isinstance(part.content, dict) and not getattr(part, "retry", False):
                if part.content.get("repeated_call") or part.content.get("recovery_mode"):
                    continue
                yield part.tool_name, part.content


def restore_rankings(deps, messages):
    for tool, data in tool_returns(messages):
        if tool in ("rank_venues", "rank_candidates", "rank_best_venues") and "error" not in data and data.get("ranking_id"):
            deps.ranking_results[data["ranking_id"]] = deepcopy(data)
    # Ограничиваем только число сохраненных результатов прошлых запросов.
    while len(deps.ranking_results) > 20:
        deps.ranking_results.pop(next(iter(deps.ranking_results)))


def action_results(messages):
    """Подтвержденные результатами инструментов операции текущего запроса."""
    saved, ids = [], []
    for tool, data in tool_returns(messages):
        if "error" in data or data.get("errors"):
            continue
        if tool == "save_recommendations" and "error" not in data and isinstance(data.get("saved"), str):
            saved.append(data["saved"])
        if tool in ("book_table", "cancel_booking") and data.get("demo") is True and data.get("status") in ("confirmed", "already_exists", "cancelled", "already_cancelled") and isinstance(data.get("booking_id"), str):
            if data["booking_id"] not in ids:
                ids.append(data["booking_id"])
    return saved, ids


def validate_answer(answer, deps, messages, current_messages):
    """Проверка идентификаторов, порядка и восстановление чисел из результатов Python."""
    known = {}
    evidence_ids = set()
    for tool, data in tool_returns(messages):
        if "error" in data or data.get("errors"):
            continue
        if tool == "get_review_evidence" and isinstance(data.get("gmap_id"), str) and isinstance(data.get("reviews"), list):
            evidence_ids.add(data["gmap_id"])
        rows = data.get("venues", []) if tool == "search_venues" else [data] if tool == "get_venue_profile" else []
        for row in rows:
            if row.get("gmap_id") and row.get("name"):
                known[row["gmap_id"]] = row
        if tool in ("check_availability", "book_table") and data.get("gmap_id") and data.get("venue_name") and data.get("demo") is True:
            if tool == "check_availability" or data.get("status") in ("confirmed", "already_exists"):
                known.setdefault(data["gmap_id"], {"gmap_id": data["gmap_id"], "name": data["venue_name"]})
    ranking = deps.ranking_results.get(answer.ranking_id) if answer.ranking_id else None
    if answer.ranking_id and ranking is None:
        raise ValueError("Неизвестный ranking_id")
    ranked = {row["gmap_id"]: row for row in ranking["ranked"]} if ranking else {}
    ids = [v.gmap_id for v in answer.venues]
    if len(ids) != len(set(ids)):
        raise ValueError("Повторяющиеся заведения")
    if ranking and (any(i not in ranked for i in ids) or ids != sorted(ids, key=lambda i: ranked[i]["rank"])):
        raise ValueError("Нарушен состав или порядок ранжирования")
    if not ranking:
        missing = sorted((set(ids) & evidence_ids) - known.keys())
        if missing:
            rows = query("SELECT gmap_id, name, num_of_reviews FROM venues WHERE gmap_id IN (" + ", ".join(["?"] * len(missing)) + ")", missing)
            if len({r["gmap_id"] for r in rows}) != len(rows):
                raise ValueError("Нарушение уникальности заведений")
            known.update({r["gmap_id"]: r for r in rows})
    method = ranking.get("ranking_method", "M3") if ranking else None
    for v in answer.venues:
        row = ranked.get(v.gmap_id) if ranking else known.get(v.gmap_id)
        if row is None:
            raise ValueError("Заведение отсутствует в использованных результатах инструментов")
        if not ranking and (v.score is not None or v.ranking_method is not None or v.rating_adjusted is not None or v.coverage is not None):
            raise ValueError("Оценка без результата ранжирования")
        v.name = row["name"]
        v.ranking_method = method
        v.score = row.get("score") if method == "M3" else None
        v.coverage = row.get("coverage") if method == "M3" else None
        v.rating_adjusted = row.get("rating_adjusted") if method == "B2" else None
        v.num_of_reviews = row.get("num_of_reviews")
    saved, ids = action_results(current_messages)
    if answer.saved_file and answer.saved_file not in saved:
        raise ValueError("Нет подтверждения сохранения файла")
    if any(i not in ids for i in answer.booking_ids):
        raise ValueError("Нет подтверждения операции бронирования")
    answer.saved_file = saved[-1] if saved else None
    answer.booking_ids = ids
    if saved and len(saved) > 1:
        answer.data_limitations.append("Сохраненные файлы: " + ", ".join(saved))
    if ranking and ranking.get("cuisine_note") and ranking["cuisine_note"] not in answer.data_limitations:
        answer.data_limitations.append(ranking["cuisine_note"])
    if answer.venues:
        answer.data_limitations.append("Рейтинги и отзывы исторические; текущий статус работы заведений не подтвержден.")
    if any(v.num_of_reviews is not None and v.num_of_reviews < LOW_REVIEW_COUNT_THRESHOLD for v in answer.venues):
        answer.data_limitations.append("У некоторых заведений менее 50 исторических отзывов.")
    if ids:
        answer.data_limitations.append(booking.DEMO_NOTE)
    if DB_MODE == "demo":
        answer.data_limitations.append("Используется демонстрационная база с искусственными данными.")
    answer.data_limitations = list(dict.fromkeys(answer.data_limitations))
    return AgentAnswer.model_validate(answer.model_dump())


def salvage_final(messages, deps, history_len, contract, stats=None):
    """Лимит токенов проверяется ПОСЛЕ ответа модели, поэтому готовый final_result мог быть отброшен.
    Если последний ответ модели - только итоговый ответ, проверяем его теми же правилами и сохраняем.
    Возвращает (ответ, история) или (None, None)."""
    last = messages[-1] if len(messages) > history_len and isinstance(messages[-1], ModelResponse) else None
    if last is None or last.finish_reason == "length":
        return None, None
    calls = [p for p in last.parts if isinstance(p, ToolCallPart)]
    if len(calls) != 1 or not calls[0].tool_name.startswith("final_result"):
        return None, None
    try:
        answer = AgentAnswer.model_validate(calls[0].args_as_dict())
        answer = validate_answer(answer, deps, messages, messages[history_len:])
    except ValueError:
        return None, None
    ranking = deps.ranking_results.get(answer.ranking_id) if answer.ranking_id else None
    if contract is not None:
        guard_stats = stats if stats is not None else GuardStats()
        if (contract.booking_requested and contract.booking_params_complete and guard_stats.booking_rejected
                and not guard_stats.booking_denied and not answer.booking_ids):
            return None, None
        if check_contract(contract, answer, ranking, messages[history_len:], guard_stats):
            return None, None
    closing = ModelRequest(parts=[ToolReturnPart(calls[0].tool_name, "Final result processed.", calls[0].tool_call_id)])
    return answer, list(messages) + [closing]


def run_agent(user_query: str, model=None, message_history=None, approver=deny_all):
    """Запустить один запрос. Возвращает ответ, трейс и завершенную историю диалога."""
    deps = AgentDeps()
    start = time.monotonic()
    previous = list(message_history or [])
    messages, captured = previous, []
    usage = RunUsage()
    guard = RunGuard()
    intent = analyze(user_query, dialog_turns(previous))   # V2.6.1: исход операций прошлых ходов
    guard.intent = intent
    contract = build_contract(user_query, intent)
    record = {"query": user_query, "model": str(model or os.getenv("LLM_MODEL") or MODEL),
              "prompt_version": PROMPT_VERSION, "db_mode": DB_MODE, "max_output_tokens": MAX_OUTPUT_TOKENS,
              "model_settings": {**agent_model_settings(), **(qwen_settings() if model is None and os.getenv("LLM_BASE_URL") else {})},
              "contract": contract.as_dict(), "intent": intent.as_dict(), "approvals": []}
    finished = False
    try:
        agent = build_agent(model, guard, contract, len(previous))
        restore_rankings(deps, previous)
        with capture_run_messages() as captured:
            result = agent.run_sync(user_query, deps=deps, usage_limits=USAGE_LIMITS, usage=usage, message_history=previous or None)
        messages = result.all_messages()
        rounds, approval_count, denied = 0, 0, False
        while isinstance(result.output, DeferredToolRequests):
            rounds += 1
            if rounds > MAX_APPROVAL_ROUNDS:
                raise RuntimeError("Слишком много циклов подтверждения")
            if getattr(result.output, "calls", []):
                raise RuntimeError("Неизвестные отложенные операции")
            decisions = DeferredToolResults()
            for call in result.output.approvals:
                approval_count += 1
                params = {}
                try:
                    params = operation_params(call.tool_name, call.args_as_dict())
                    errors = ["Пользователь ранее отказался или достигнут лимит подтверждений"] if denied or approval_count > MAX_APPROVAL_CALLS else booking.precheck(call.tool_name, params)
                except (KeyError, TypeError, ValueError):
                    errors = ["Некорректные параметры операции"]
                op = TOOL_OPERATION.get(call.tool_name)
                if op and not intent.allows(op):
                    # V2.6: карточку подтверждения не показываем по инструкции из недоверенного текста.
                    guard.stats.side_effects_blocked.append(call.tool_name)
                    errors = [blocked_operation_message(op, intent)["error"]]
                request = {"tool": call.tool_name, "params": params, "demo": True}
                entry = {"tool_call_id": call.tool_call_id, **request}
                if errors:
                    if call.tool_name == "book_table":
                        guard.stats.booking_rejected = True
                    record["approvals"].append({**entry, "decision": "auto_rejected", "errors": errors})
                    booking.log_event("rejected_precheck", params.get("booking_id"), {**request, "errors": errors})
                    decisions.approvals[call.tool_call_id] = ToolDenied("Операция не выполнена: " + "; ".join(errors))
                    continue
                try:
                    approved = approver(deepcopy(request)) is True
                except (EOFError, KeyboardInterrupt):
                    approved = False
                record["approvals"].append({**entry, "decision": "approved" if approved else "denied"})
                if approved:
                    deps.approved[call.tool_call_id] = params
                    decisions.approvals[call.tool_call_id] = True
                else:
                    denied = True
                    if call.tool_name == "book_table":
                        guard.stats.booking_denied = True
                    booking.log_event("denied_by_user", params.get("booking_id"), request)
                    decisions.approvals[call.tool_call_id] = ToolDenied("Пользователь отказался. Не повторяйте операцию.")
            captured = []
            with capture_run_messages() as captured:
                result = agent.run_sync(deps=deps, usage_limits=USAGE_LIMITS, usage=usage, message_history=messages, deferred_tool_results=decisions)
            messages = result.all_messages()
            deps.approved.clear()
        answer = result.output  # уже проверен check_answer внутри цикла
        finished = True
        record["finish_reason"] = "recovered" if guard.stats.recovery_used else "completed"
        record["contract_validated"] = True
        if contract.booking_requested and contract.booking_params_complete and guard.stats.booking_rejected and not guard.stats.booking_denied and not answer.booking_ids:
            record.update(finish_reason="error", error="BookingNotCompleted", contract_validated=False)
            answer.answer = "Демонстрационная бронь не создана: операция была отклонена."
            finished = False
    except UsageLimitExceeded as e:
        record["limit_error"] = str(e)
        history = list(captured) if captured else messages
        answer, salvaged = (salvage_final(history, deps, len(previous), contract, guard.stats)
                            if "token" in str(e).lower() else (None, None))
        if answer is not None:
            messages, finished = salvaged, True
            record["finish_reason"] = "completed_after_limit"
            record["contract_validated"] = True
        else:
            record["finish_reason"] = "limit_exceeded"
            answer = AgentAnswer(answer="Не удалось завершить задачу: достигнут лимит работы агента.")
    except Exception as e:
        record.update(finish_reason="error", error=type(e).__name__, error_message=str(e)[:500])
        answer = AgentAnswer(answer="Не удалось завершить задачу или проверить итоговый ответ.", data_limitations=["Тип ошибки: " + type(e).__name__])
    finally:
        deps.approved.clear()
    if not finished:
        # capture_run_messages сохраняет историю даже при ошибке обращения к модели.
        if captured and len(captured) >= len(messages) and list(captured[:len(messages)]) == messages:
            messages = list(captured)
        saved, ids = action_results(messages[len(previous):])
        answer.saved_file = saved[-1] if saved else None
        answer.booking_ids = ids
        if saved or ids:
            answer.data_limitations.append("Некоторые операции успели выполниться до ошибки. Проверьте указанные файлы и демонстрационные брони; не повторяйте их автоматически.")
        if ids:
            answer.data_limitations.append(booking.DEMO_NOTE)
    if finished and guard.stats.recovery_unmet:
        record["contract_validated"] = False
        record["recovery_unmet"] = list(dict.fromkeys(guard.stats.recovery_unmet))
        answer.data_limitations.append("Задача выполнена не полностью: ответ восстановлен после зацикливания вызовов "
                                       "инструментов и не прошел проверку условий запроса (" + ", ".join(
                                           UNMET_TEXT.get(k, k) for k in record["recovery_unmet"]) + "). "
                                       "Список может не соответствовать всем условиям; повторите запрос.")
    elif finished and guard.stats.recovery_used:
        answer.data_limitations.append("Ответ восстановлен после зацикливания вызовов инструментов: он построен "
                                       "только по уже полученным результатам. Пройдены доступные программные проверки; полноту свободного текста оценивают отдельно.")
    record.setdefault("contract_validated", False)
    record["recovery_outcome"] = ("validated" if finished and record["contract_validated"] else "incomplete") if guard.stats.recovery_used else None
    record["guard"] = guard.stats.as_dict()
    record.update(answer=answer.model_dump(), latency_sec=round(time.monotonic() - start, 2), input_tokens=usage.input_tokens,
                  output_tokens=usage.output_tokens, llm_requests=usage.requests, tool_calls=usage.tool_calls)
    record["steps"] = messages_to_steps(messages[len(previous):])
    results = {s.get("tool_call_id"): s.get("content") for s in record["steps"] if s["kind"] == "tool-return"}
    for item in record["approvals"]:
        item["result"] = results.get(item["tool_call_id"])
    try:
        record["trace_file"] = save_trace(record).name
    except (OSError, ValueError, TypeError):
        record["trace_file"] = None
        record["trace_error"] = "Не удалось сохранить трейс"
    # Не передаем незавершенную цепочку tool calls следующему запросу.
    return answer, record, messages if finished else previous
