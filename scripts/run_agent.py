"""
Диалог с агентом в терминале.

Запуск (из папки проекта):
    python scripts/run_agent.py

Для выхода введите: выход
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # чтобы Python нашел папку src

from src.agent import run_agent
from src.database import DB_MODE

TITLES = {"book_table": "СОЗДАТЬ ДЕМОНСТРАЦИОННУЮ БРОНЬ", "cancel_booking": "ОТМЕНИТЬ ДЕМОНСТРАЦИОННУЮ БРОНЬ"}
LABELS = {"gmap_id": "Заведение", "date": "Дата", "time": "Время", "party_size": "Гостей",
          "guest_name": "Имя", "booking_id": "Номер брони"}


def ask_human(request):
    """Human-in-the-loop: показать точные параметры операции и спросить да или нет."""
    print("\n" + "-" * 50)
    print("Требуется подтверждение:", TITLES.get(request["tool"], request["tool"]))
    params = request["params"]
    if "gmap_id" in params:
        from src.tools import get_venue_profile
        venue = get_venue_profile(params["gmap_id"])
        print(f"   {venue.get('name', '?')}, {venue.get('address', '?')}")
    for key, value in params.items():
        print(f"   {LABELS.get(key, key)}: {value}")
    print("   Бронь демонстрационная; дата и время Нью-Йорка. Заведение о ней не узнает.")
    print("-" * 50)
    while True:
        reply = input("Подтвердить? (да/нет): ").strip().lower()
        if reply in ("да", "д", "yes", "y"):
            return True
        if reply in ("нет", "н", "no", "n"):
            return False


def print_answer(answer, record):
    print("\nАгент:", answer.answer)
    for i, v in enumerate(answer.venues, start=1):
        score = ""
        if v.ranking_method == "M3" and v.score is not None:
            score = f" (M3 = {v.score:.3f}, покрытие {v.coverage:.0%})" if v.coverage is not None else f" (M3 = {v.score:.3f})"
        elif v.ranking_method == "B2" and v.rating_adjusted is not None:
            score = f" (B2 = {v.rating_adjusted:.3f}/5)"
        elif v.ranking_method == "B1" and v.num_of_reviews is not None:
            score = f" (B1: {v.num_of_reviews} отзывов)"
        print(f"  {i}. {v.name}{score} - {v.reason}")
    if answer.data_limitations:
        print("Ограничения данных:")
        for item in answer.data_limitations:
            print("  -", item)
    if answer.booking_ids:
        print("Демонстрационные брони:", ", ".join(answer.booking_ids))
    if answer.saved_file:
        print("Файл сохранен: outputs/" + answer.saved_file)
    print(f"[время {record['latency_sec']} с, вызовов инструментов {record.get('tool_calls', '-')}, "
          f"трейс {record.get('trace_file') or 'не сохранен'}]\n")


def main():
    history = None  # история диалога, чтобы агент помнил предыдущую подборку
    print("NYC Food Agent. Введите запрос (или 'выход').")
    if DB_MODE == "demo":
        print("ВНИМАНИЕ: работает ДЕМО-база с искусственными данными. "
              "Для настоящих данных укажите в .env: DB_MODE=real")
    while True:
        try:
            text = input("\nВы: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in ("выход", "exit", "quit"):
            break
        if not text:
            continue
        answer, record, messages = run_agent(text, message_history=history, approver=ask_human)
        if messages:
            history = messages
        print_answer(answer, record)


if __name__ == "__main__":
    main()
