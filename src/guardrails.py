"""
Программные ограничители поведения LLM (версия V2.4, по итогам ревизии).

Что здесь есть и почему (по трассировкам V2.2-V2.3):

1. RepetitionGuardModel - обертка модели. Удаляет из одного ответа LLM одинаковые вызовы
   инструментов и обрезанные вызовы с несуществующим именем ("rank_best {}" при обрыве
   генерации на max_tokens). В трейсах были ответы с 61, 87 и 665 одинаковыми вызовами:
   Pydantic AI проверяет tool_calls_limit по всему пакету сразу и завершал задачу,
   хотя для нее хватало одного вызова.

2. LoopGuardToolset - обертка набора инструментов. Не выполняет повторно вызов чтения
   с теми же аргументами в рамках одного запроса пользователя и возвращает модели
   подсказку. Если модель продолжает повторять, включается режим восстановления:
   модель больше не видит инструментов и может только сформировать итоговый ответ
   по уже полученным результатам. Восстановление не гарантирует успешного завершения задачи.

3. TaskContract - проверка фактического выполнения запроса, независимая от слов модели:
   число заведений ("ровно 3"), бронирование при явной просьбе и всех параметрах,
   сохранение по просьбе пользователя. Нарушение возвращается модели как ModelRetry.

4. Намерение пользователя (V2.6, сценарий R37 Real Eval). save_recommendations выполняется,
   только если пользователь прямо попросил сохранить в собственном тексте, а не внутри цитаты,
   отзыва или пересланного сообщения (src/user_intent.py). Вместо выполнения модель получает
   указание ответить на собственный запрос или уточнить. Бронь и отмена проверяются так же до
   показа карточки подтверждения (agent.run_agent) и повторно здесь, перед выполнением.

5. Сохранение обязательных фильтров при исправлении вызова (V2.6, сценарий R14). Если вызов
   ранжирования или поиска завершился ошибкой, а исправленный вызов того же инструмента теряет
   фильтры, к которым ошибка не относилась (например, venue_types после ошибки в списке кухонь),
   вызов не выполняется и модель получает подсказку вернуть фильтры. Повтор того же вызова после
   подсказки выполняется: охрана не должна блокировать сознательное решение.

Безопасность не ослабляется: мутирующие инструменты (book_table, cancel_booking,
save_recommendations) не кэшируются и не повторяются охраной; подтверждение брони
по-прежнему запрашивает Pydantic AI (DeferredToolRequests), а не текст модели.
"""

import json
from dataclasses import dataclass, field, replace

from pydantic_ai import ModelRetry
from pydantic_ai.messages import ModelResponse, ThinkingPart, ToolCallPart
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.toolsets import WrapperToolset
from .task_contract import TaskContract, build_contract, check_contract, current_returns, RANKING_TOOLS
from .user_intent import TOOL_OPERATION, UserIntent, blocked_operation_message

OUTPUT_TOOL_NAME = "final_result"   # имя инструмента итогового ответа в Pydantic AI по умолчанию
READ_ONLY_TOOLS = {"resolve_preferences", "search_venues", "get_venue_profile", "get_venue_sentiment",
                   "rank_venues", "rank_candidates", "rank_best_venues", "get_review_evidence",
                   "check_availability", "list_bookings"}
BOOKING_STATE_TOOLS = {"check_availability", "list_bookings"}   # зависят от броней: кэш сбрасывается
MUTATING_TOOLS = {"book_table", "cancel_booking", "save_recommendations"}
MAX_BLOCKED_REPEATS = 3   # после трех предупреждений следующий повтор включает восстановление
FILTER_TOOLS = RANKING_TOOLS | {"search_venues"}
# Обязательные фильтры и слова, по которым видно, что ошибка касалась именно этого фильтра.
FILTER_ERROR_WORDS = {"borough": ("район", "borough"), "venue_types": ("тип", "venue_type"),
                      "cuisines": ("кухн", "cuisine"), "max_price_level": ("цен", "price"),
                      "min_rating": ("рейтинг", "rating"), "dohmh_reliable_only": ("dohmh",),
                      "min_reviews": ("отзыв", "review")}


@dataclass
class GuardStats:
    """Счетчики охраны одного запроса пользователя; попадают в трейс."""
    raw_function_calls: int = 0
    duplicate_calls_dropped: int = 0
    invalid_calls_dropped: int = 0
    max_identical_in_response: int = 0
    truncated_responses: int = 0
    repeated_calls_blocked: int = 0
    recovery_used: bool = False
    contract_retries: list = field(default_factory=list)
    booking_denied: bool = False
    booking_rejected: bool = False
    side_effects_blocked: list = field(default_factory=list)   # V2.6: операции без прямой просьбы пользователя
    filter_drop_warnings: int = 0                               # V2.6: исправленный вызов терял фильтры
    recovery_unmet: list = field(default_factory=list)           # V2.6: условия, не выполненные восстановленным ответом

    def as_dict(self):
        return dict(self.__dict__)


def canonical_call(name, args):
    """Ключ вызова: имя + аргументы с отсортированными ключами."""
    return name + json.dumps(args, ensure_ascii=False, sort_keys=True, default=str)


@dataclass
class LoopState:
    calls: dict = field(default_factory=dict)      # ключ вызова -> краткая сводка результата
    blocked: int = 0
    recovery_mode: bool = False
    failed: dict = field(default_factory=dict)     # инструмент -> (аргументы, текст ошибки) последнего ошибочного вызова
    warned: set = field(default_factory=set)       # вызовы, по которым подсказка о фильтрах уже выдана


@dataclass
class RunGuard:
    """Состояние охраны одного запроса пользователя (создается заново в run_agent)."""
    stats: GuardStats = field(default_factory=GuardStats)
    loop: LoopState = field(default_factory=LoopState)
    intent: UserIntent | None = None   # V2.6: None - проверка намерения не выполняется (прямой вызов в тестах)


# ---------------------------------------------------------------- 1. повторы внутри одного ответа

class RepetitionGuardModel(WrapperModel):
    def __init__(self, wrapped, guard: RunGuard):
        super().__init__(wrapped)
        self.guard = guard

    async def request(self, messages, model_settings, model_request_parameters):
        if self.guard.loop.recovery_mode:
            # Режим восстановления: модели доступен только итоговый ответ.
            model_request_parameters = replace(model_request_parameters, function_tools=[])
        response = await super().request(messages, model_settings, model_request_parameters)
        return clean_response(response, model_request_parameters, self.guard.stats)


def clean_response(response: ModelResponse, params, stats: GuardStats) -> ModelResponse:
    output_names = {t.name for t in params.output_tools}
    allowed = {t.name for t in params.function_tools} | output_names
    stats.raw_function_calls += sum(isinstance(p, ToolCallPart) and p.tool_name not in output_names for p in response.parts)
    if response.finish_reason == "length":
        stats.truncated_responses += 1
    seen, counts, valid, invalid = set(), {}, [], []
    for part in response.parts:
        if not isinstance(part, ToolCallPart):
            valid.append(part)
            continue
        try:
            key = canonical_call(part.tool_name, part.args_as_dict())
        except (ValueError, TypeError):
            invalid.append(part)
            continue
        if part.tool_name not in allowed:
            invalid.append(part)
            continue
        counts[key] = counts.get(key, 0) + 1
        if key in seen:
            stats.duplicate_calls_dropped += 1
            continue
        seen.add(key)
        valid.append(part)
    if counts:
        stats.max_identical_in_response = max(stats.max_identical_in_response, max(counts.values()))
    if invalid and any(isinstance(p, ToolCallPart) for p in valid):
        stats.invalid_calls_dropped += len(invalid)
    else:
        valid.extend(invalid)   # единственный вызов не трогаем: Pydantic AI сам вернет модели ошибку
    if len(valid) == len(response.parts):
        return response
    return replace(response, parts=valid)


# ---------------------------------------------------------------- 2. повторы между итерациями

def _summary(name, result):
    if not isinstance(result, dict):
        return {"result": str(result)[:200]}
    keys = ["ranking_id", "ranking_method", "returned", "total_candidates", "eligible_candidates",
            "available", "gmap_id", "matching_reviews", "error", "errors"]
    return {k: result[k] for k in keys if k in result}


def _hint(name, args):
    if name in RANKING_TOOLS:
        limit = args.get("limit")
        return ("Используйте уже полученный результат. Если нужно другое число заведений, вызовите инструмент "
                "с другим limit" + ("" if limit else " (limit не был передан, использовано значение по умолчанию)")
                + " или возьмите первые N из ranked. Иначе сформируйте итоговый ответ.")
    return "Используйте уже полученный результат или сформируйте итоговый ответ."


RECOVERY_MESSAGE = {"recovery_mode": True,
                    "error": "Обнаружено зацикливание: инструменты отключены. Сформируйте итоговый ответ только по "
                             "уже полученным выше результатам инструментов; не выдумывайте данные. Если данных "
                             "не хватает, честно укажите это в data_limitations."}


@dataclass
class LoopGuardToolset(WrapperToolset):
    guard: RunGuard = field(default_factory=RunGuard)

    async def call_tool(self, name, tool_args, ctx, tool):
        state, stats = self.guard.loop, self.guard.stats
        if state.recovery_mode:
            return RECOVERY_MESSAGE
        op = TOOL_OPERATION.get(name)
        intent = self.guard.intent
        if op and intent is not None and not intent.allows(op):
            # Сохранение не требует подтверждения человека, поэтому это единственный рубеж для него.
            # Бронь и отмену run_agent отклоняет до карточки подтверждения; здесь повторная проверка.
            stats.side_effects_blocked.append(name)
            return blocked_operation_message(op, intent)
        key = canonical_call(name, tool_args)
        dropped = self._dropped_filters(name, tool_args, key)
        if dropped:
            state.warned.add(key)
            stats.filter_drop_warnings += 1
            previous_args, error = state.failed[name]
            kept = ", ".join(f"{k}={previous_args[k]!r}" for k in dropped)
            return {"error": "Вызов не выполнен: по сравнению с предыдущим вызовом, завершившимся ошибкой "
                             f"({error[:200]}), пропущены фильтры {kept}. Ошибка к ним не относилась. Если "
                             "пользователь их не отменял, повторите вызов с этими фильтрами и исправьте только "
                             "ошибочный параметр.", "filters_dropped": dropped}
        if name in READ_ONLY_TOOLS and key in state.calls:
            state.blocked += 1
            stats.repeated_calls_blocked += 1
            if state.blocked > MAX_BLOCKED_REPEATS:
                state.recovery_mode = True
                stats.recovery_used = True
                return RECOVERY_MESSAGE
            return {"repeated_call": True, "tool": name,
                    "message": "Этот вызов с теми же аргументами уже выполнен в текущем запросе, результат есть "
                               "выше в истории. Повторно он не выполнялся.",
                    "previous_result": state.calls[key], "hint": _hint(name, tool_args)}
        result = await super().call_tool(name, tool_args, ctx, tool)
        if name in FILTER_TOOLS:
            if isinstance(result, dict) and isinstance(result.get("error"), str):
                state.failed[name] = (dict(tool_args), result["error"])
            elif isinstance(result, dict):
                state.failed.pop(name, None)
        if name in MUTATING_TOOLS:
            if name == "book_table" and (not isinstance(result, dict) or result.get("status") not in ("confirmed", "already_exists")):
                stats.booking_rejected = True
            for k in [k for k in state.calls if any(k.startswith(t) for t in BOOKING_STATE_TOOLS)]:
                del state.calls[k]
        elif name in READ_ONLY_TOOLS and isinstance(result, dict) and "error" not in result and not result.get("errors"):
            state.calls[key] = _summary(name, result)
        return result

    def _dropped_filters(self, name, args, key):
        """Фильтры ошибочного вызова, которые исправленный вызов потерял без связи с ошибкой."""
        state = self.guard.loop
        if name not in FILTER_TOOLS or name not in state.failed or key in state.warned:
            return []
        previous_args, error = state.failed[name]
        low = error.lower()
        return [k for k, words in FILTER_ERROR_WORDS.items()
                if previous_args.get(k) not in (None, False, [], "") and args.get(k) in (None, False, [], "")
                and not any(w in low for w in words)]


# ---------------------------------------------------------------- 3. проверка выполнения запроса

# Детерминированный контракт вынесен отдельно, API модуля сохранен.


def thinking_chars(response: ModelResponse) -> int:
    return sum(len(p.content or "") for p in response.parts if isinstance(p, ThinkingPart))


__all__ = ["RepetitionGuardModel", "LoopGuardToolset", "RunGuard", "LoopState", "GuardStats",
           "TaskContract", "build_contract", "check_contract", "thinking_chars", "OUTPUT_TOOL_NAME", "ModelRetry"]
