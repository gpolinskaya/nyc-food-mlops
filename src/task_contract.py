"""Детерминированные частичные проверки явных условий запроса, без вызовов LLM.
Не заменяют независимый Eval и не доказывают семантическую полноту произвольного ответа.

V2.6 (Real Eval, сценарий R37): условия ищутся только в собственной речи пользователя.
Цитаты, отзывы, пересланные сообщения и другие недоверенные фрагменты отделяются модулем
user_intent; операции, упомянутые только в них, контракт не требует выполнить.
Число рекомендаций распознается и словами ("пять ресторанов", "топ-6").
"""
import re
from dataclasses import dataclass, field

from .user_intent import UserIntent, analyze

RANKING_TOOLS = {"rank_venues", "rank_candidates", "rank_best_venues"}

NEGATION = r"(не\s+(?:надо\s+)?(?:за)?брон|ничего\s+не\s+брон|без\s+брон|не\s+созда\w*\s+брон)"
BOOKING = r"(\bзабронируй\b|\bзабронируйте\b|\bзабронь\b|\b(?:хочу|прошу|нужно)\s+забронировать\b|\b(?:создай|оформи)\s+(?:\w+\s+)?брон)"


@dataclass
class TaskContract:
    exact_count: int | None = None
    max_count: int | None = None
    booking_requested: bool = False
    booking_params_complete: bool = False
    save_requested: bool = False
    save_filename: str | None = None
    allowed_operations: list = field(default_factory=list)   # V2.6: операции, которые пользователь прямо просил
    untrusted_operations: list = field(default_factory=list)  # V2.6: упомянуты только в недоверенном тексте

    def as_dict(self):
        return dict(self.__dict__)


NUMBER_WORDS = {
    "один": 1, "одно": 1, "одного": 1, "одну": 1, "два": 2, "две": 2, "двух": 2, "три": 3, "трех": 3,
    "четыре": 4, "четырех": 4, "пять": 5, "пяти": 5, "шесть": 6, "шести": 6, "семь": 7, "семи": 7,
    "восемь": 8, "восьми": 8, "девять": 9, "девяти": 9, "десять": 10, "десяти": 10,
}
SUBJECT = r"(?:лучш|самы|заведен|рестора|бар|кафе|кофейн|пиццер|пекар|вариант|мест[ао]?\b|кондитер|закусоч|фудтрак)"


def _count(text: str):
    """(exact, max) по явному числу рекомендаций. Число гостей, отзывов и цена не учитываются."""
    q = text.lower().replace("ё", "е")
    num = r"(\d{1,2}|" + "|".join(sorted(NUMBER_WORDS, key=len, reverse=True)) + r")"
    value = lambda token: int(token) if token.isdigit() else NUMBER_WORDS[token]
    m = re.search(r"\bдо\s+" + num + r"\s+" + SUBJECT, q)
    if m:
        return None, value(m.group(1))
    m = re.search(r"\b(?:топ|top)[-\s]?(\d{1,2})\b", q)
    if m:
        return int(m.group(1)), None
    m = re.search(r"\b(?:ровно\s+)?" + num + r"\s+(?:[а-я]+\s+){0,3}?" + SUBJECT, q)
    if m and not re.search(r"(?:на|для)\s+$", q[:m.start()]):
        return value(m.group(1)), None
    return None, None


def build_contract(user_query: str, intent: UserIntent | None = None) -> TaskContract:
    """Детерминированный разбор запроса. Намеренно консервативный: при сомнении проверка не включается.
    intent - результат user_intent.analyze с учетом истории диалога; без него анализируется только запрос."""
    intent = intent or analyze(user_query)
    own = intent.direct_text
    q = own.lower()
    c = TaskContract()
    c.allowed_operations = [op for op in ("save", "booking", "cancel") if intent.allows(op)]
    c.untrusted_operations = list(intent.untrusted_only)
    c.exact_count, c.max_count = _count(own)
    if intent.requested.get("booking"):
        c.booking_requested = True
        has_date = re.search(r"\d{4}-\d{2}-\d{2}", q)
        has_time = re.search(r"\b\d{1,2}:\d{2}\b", q)
        has_party = re.search(r"\d+\s+гост|на\s+\d+\s+(челов|персон)", q)
        has_name = re.search(r"\bимя\b|\bна\s+имя\b", q)
        c.booking_params_complete = bool(has_date and has_time and has_party and has_name)
    if intent.requested.get("save"):
        filename = re.search(r"[\w./\\-]+\.(csv|json)\b", own, re.I)
        c.save_requested = not (filename and re.search(r"[/\\]|\.\.", filename.group(0)))
        if c.save_requested and filename:
            c.save_filename = filename.group(0)
    return c


def current_returns(messages):
    for msg in messages:
        for part in msg.parts:
            if getattr(part, "part_kind", None) == "tool-return" and not getattr(part, "retry", False):
                if isinstance(part.content, dict) and (part.content.get("repeated_call") or part.content.get("recovery_mode")):
                    continue
                yield part.tool_name, part.content


def saved_file_exists(name: str) -> bool:
    """Проверяем существование безопасного файла в фактической папке экспорта."""
    from pathlib import Path
    from .security import safe_output_path
    try:
        return safe_output_path(name, Path(name).suffix.lstrip(".")).is_file()
    except (OSError, ValueError):
        return False


def check_contract(contract: TaskContract, answer, ranking, current_messages, stats):
    """Проверка наблюдаемых условий; нарушения не исчезают после первого замечания.
    Не является полной семантической проверкой произвольных запросов.
    """
    rets = [(name, data) for name, data in current_returns(current_messages)
            if isinstance(data, dict) and "error" not in data and not data.get("errors")]
    issues = []
    if contract.exact_count is not None:
        n = contract.exact_count
        # Успешное ранжирование с достаточным пулом нельзя скрыть, убрав ranking_id.
        ranks = [data for name, data in rets if name in RANKING_TOOLS and isinstance(data.get("ranked"), list)]
        reference = ranking if ranking is not None else (ranks[-1] if ranks else None)
        searches = [data for name, data in rets if name == "search_venues" and isinstance(data.get("venues"), list)]
        eligible = (reference.get("eligible_candidates") if reference is not None else
                    searches[-1].get("total_found") if searches else None)
        expected = min(n, eligible) if isinstance(eligible, int) else n
        if (reference is not None or searches or not answer.needs_clarification) and (
                len(answer.venues) != expected or (reference is not None and expected > 0 and not answer.ranking_id)):
            issues.append(("exact_count", f"Пользователь просил ровно {n} заведений. Верните {expected} "
                           "заведений по результатам инструментов, с ranking_id при ранжировании; "
                           "при необходимости вызовите инструмент с правильным limit."))
        elif reference is not None and answer.ranking_id and [v.gmap_id for v in answer.venues] != [r["gmap_id"] for r in reference["ranked"][:expected]]:
            issues.append(("exact_count", "Верните первые N заведений из ранжирования, а не произвольное подмножество."))
        elif (reference is not None or searches) and expected > 0 and answer.needs_clarification:
            issues.append(("exact_count", "Данные для подборки уже получены. Не заменяйте ответ уточнением."))
    if contract.max_count is not None and len(answer.venues) > contract.max_count:
        issues.append(("max_count", f"Пользователь просил не более {contract.max_count} заведений."))
    if contract.booking_requested and contract.booking_params_complete and not stats.booking_denied and not stats.booking_rejected:
        availability = [data for name, data in rets if name == "check_availability" and isinstance(data.get("available"), bool)]
        booked = any(name == "book_table" and data.get("demo") is True and data.get("status") in ("confirmed", "already_exists")
                     and data.get("booking_id") in answer.booking_ids for name, data in rets)
        if not booked and availability and availability[-1]["available"]:
            a = availability[-1]
            issues.append(("booking", "Подтверждение текстом не требуется. Вызовите book_table с "
                           f"gmap_id={a.get('gmap_id')}, date={a.get('date')}, time={a.get('time')}, "
                           f"party_size={a.get('party_size')} и именем из запроса. Подтверждает только человек. "
                           "Если операция уже отклонена, не повторяйте ее автоматически."))
        elif not booked and not availability and not answer.needs_clarification:
            issues.append(("booking", "Нет подтвержденной брони или проверки доступности. Проверьте доступность; "
                           "не утверждайте, что бронь создана."))
    if contract.save_requested:
        saved = any(name == "save_recommendations" and isinstance(data.get("saved"), str)
                    and data["saved"] == answer.saved_file
                    and (not contract.save_filename or data["saved"].casefold() == contract.save_filename.casefold())
                    and saved_file_exists(data["saved"]) for name, data in rets)
        if not saved:
            issues.append(("save", "Нет успешного сохранения запрошенного файла. Используйте save_recommendations "
                           "с корректными параметрами; не повторяйте уже выполненную операцию."))
    if issues:
        kind, text = issues[0]
        stats.contract_retries.append(kind)
        return text
    return None

