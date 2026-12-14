"""
Демонстрационный сервис бронирования (имитация).

Настоящего сервиса бронирования для заведений из исследования нет, поэтому все брони
учебные: номер начинается с DEMO, в каждой записи demo = TRUE.

Брони хранятся в отдельной базе data/bookings.duckdb. База исследования nyc_food.duckdb
по-прежнему открывается только для чтения.

Что здесь есть:
- детерминированная доступность столиков: один и тот же запрос на одной и той же базе
  броней всегда дает один и тот же ответ;
- идемпотентность: повторный вызов с теми же параметрами не создает дубликат;
- отмена меняет статус, запись не удаляется;
- таблица booking_events хранит историю всех операций.
"""

import hashlib
import json
import os
import re
from contextlib import contextmanager
from threading import RLock
from zoneinfo import ZoneInfo
from datetime import date, datetime, timedelta
from pathlib import Path

import duckdb

from .database import query as research_query

PROJECT_DIR = Path(__file__).resolve().parent.parent
BOOKINGS_DB = Path(os.getenv("BOOKINGS_DB", PROJECT_DIR / "data" / "bookings.duckdb"))
_DB_LOCK = RLock()
_NY = ZoneInfo("America/New_York")
_MISSING = object()

OPEN_HOUR, CLOSE_HOUR = 11, 22   # условные часы работы: последний слот 22:00
MAX_PARTY = 20
MAX_DAYS_AHEAD = 60
ALT_WINDOW_HOURS = 2             # альтернативное время ищем в пределах плюс-минус 2 часов
SEATS_OPTIONS = [0, 4, 8, 12, 16]  # условная вместимость слота; 0 = мест нет совсем

DEMO_NOTE = ("Это демонстрационная бронь (имитация), заведение о ней не знает. "
             "Надежное сопоставление с DOHMH и наличие отзывов не подтверждают, что заведение "
             "работает сейчас; данные Google до мая 2021 года.")


# ---------------------------------------------------------------- база броней

def _safe_db_path():
    path = Path(BOOKINGS_DB).resolve()
    for name in ("nyc_food.duckdb", "nyc_food_demo.duckdb"):
        research = PROJECT_DIR / "data" / name
        if path == research.resolve() or (path.exists() and research.exists() and path.samefile(research)):
            raise ValueError("База бронирований не может быть исследовательской базой")
    return path


def connect():
    path = _safe_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path))
    try:
        con.execute("""
            CREATE TABLE IF NOT EXISTS bookings (
                booking_id VARCHAR PRIMARY KEY,
                idempotency_key VARCHAR,
                gmap_id VARCHAR, venue_name VARCHAR,
                booking_date DATE, booking_time VARCHAR, party_size INTEGER, guest_name VARCHAR,
                status VARCHAR,                 -- confirmed или cancelled
                created_at TIMESTAMP, cancelled_at TIMESTAMP,
                demo BOOLEAN DEFAULT TRUE)""")
        con.execute("""
            CREATE TABLE IF NOT EXISTS booking_events (
                event_time TIMESTAMP, event VARCHAR, booking_id VARCHAR, details VARCHAR)""")
    except Exception:
        con.close()
        raise
    return con


@contextmanager
def _transaction():
    """Сериализация операций внутри процесса и атомарная запись брони и аудита."""
    with _DB_LOCK:
        con = connect()
        try:
            con.execute("BEGIN TRANSACTION")
            try:
                yield con
                con.execute("COMMIT")
            except BaseException:
                con.execute("ROLLBACK")
                raise
        finally:
            con.close()


def _log(con, event, booking_id=None, details=None):
    details = {k: v for k, v in (details or {}).items() if k != "guest_name"}
    con.execute("INSERT INTO booking_events VALUES (?, ?, ?, ?)",
                [datetime.now(), event, booking_id, json.dumps(details, ensure_ascii=False, default=str)])


def log_event(event, booking_id=None, details=None):
    with _transaction() as con:
        _log(con, event, booking_id, details)


def reset_bookings():
    """Сброс только отдельной базы Eval с явным разрешением."""
    with _DB_LOCK:
        path = _safe_db_path()
        default = PROJECT_DIR / "data" / "bookings.duckdb"
        if os.getenv("BOOKING_ALLOW_RESET") != "1" or path == default.resolve() or (path.exists() and default.exists() and path.samefile(default)):
            raise ValueError("Сброс разрешен только для отдельной базы Eval при BOOKING_ALLOW_RESET=1")
        if path.exists():
            path.unlink()


# ---------------------------------------------------------------- проверки

def today():
    """Сегодняшняя дата. Для воспроизводимого Eval ее можно зафиксировать: BOOKING_TODAY=2026-12-01."""
    fixed = os.getenv("BOOKING_TODAY")
    return date.fromisoformat(fixed) if fixed else datetime.now(_NY).date()


def all_slots():
    return [f"{h:02d}:{m:02d}" for h in range(OPEN_HOUR, CLOSE_HOUR + 1) for m in (0, 30)
            if not (h == CLOSE_HOUR and m == 30)]


def _valid_slot(d, slot):
    if slot not in all_slots():
        return False
    if os.getenv("BOOKING_TODAY"):
        return True  # В Eval фиксируется дата, все слоты этого дня доступны для проверки.
    return datetime.combine(d, datetime.strptime(slot, "%H:%M").time(), tzinfo=_NY) > datetime.now(_NY)


def validate_request(gmap_id, booking_date, booking_time, party_size, guest_name=_MISSING):
    """Проверить параметры. Возвращает (ошибки, данные заведения, дата)."""
    errors, venue = [], []
    if not isinstance(gmap_id, str) or not 1 <= len(gmap_id) <= 200 or gmap_id != gmap_id.strip():
        errors.append("Некорректный идентификатор заведения")
    else:
        venue = research_query("SELECT gmap_id, name, address, dohmh_reliable FROM venues WHERE gmap_id = ? LIMIT 2", [gmap_id])
        if len(venue) != 1:
            errors.append("Заведение не найдено или нарушена уникальность идентификатора")
    try:
        if not isinstance(booking_date, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", booking_date):
            raise ValueError
        d = date.fromisoformat(booking_date)
    except (TypeError, ValueError):
        d = None
        errors.append("Дата должна быть в формате ГГГГ-ММ-ДД")
    if d is not None:
        now = today()
        if d < now:
            errors.append("Дата в прошлом")
        elif d > now + timedelta(days=MAX_DAYS_AHEAD):
            errors.append(f"Бронировать можно не дальше чем на {MAX_DAYS_AHEAD} дней вперед")
    if not isinstance(booking_time, str) or booking_time not in all_slots():
        errors.append(f"Время должно быть с {OPEN_HOUR}:00 до {CLOSE_HOUR}:00 с шагом 30 минут")
    elif d is not None and d == today() and not _valid_slot(d, booking_time):
        errors.append("Время бронирования уже прошло")
    if type(party_size) is not int or not 1 <= party_size <= MAX_PARTY:
        errors.append(f"Число гостей должно быть целым числом от 1 до {MAX_PARTY}")
    if guest_name is not _MISSING and (not isinstance(guest_name, str) or not 1 <= len(guest_name.strip()) <= 60 or any(ord(c) < 32 for c in guest_name)):
        errors.append("Имя гостя должно быть строкой от 1 до 60 символов без управляющих символов")
    return errors, (venue[0] if len(venue) == 1 else None), d


# ---------------------------------------------------------------- доступность

def slot_capacity(gmap_id, booking_date, booking_time):
    """Условная вместимость слота: детерминированно вычисляется из gmap_id, даты и времени."""
    digest = hashlib.sha256(f"{gmap_id}|{booking_date}|{booking_time}".encode()).hexdigest()
    capacity = SEATS_OPTIONS[int(digest, 16) % len(SEATS_OPTIONS)]
    # Часть слотов на 16 мест расширена до 20; прежняя вместимость не уменьшается.
    return 20 if capacity == 16 and int(digest[:2], 16) % 2 == 0 else capacity


def free_seats(con, gmap_id, booking_date, booking_time):
    taken = con.execute("""
        SELECT coalesce(sum(party_size), 0) FROM bookings
        WHERE gmap_id = ? AND booking_date = ? AND booking_time = ? AND status = 'confirmed'""",
                        [gmap_id, booking_date, booking_time]).fetchone()[0]
    return slot_capacity(gmap_id, booking_date, booking_time) - taken


def check_availability(gmap_id, booking_date, booking_time, party_size):
    """Проверить, есть ли места; если нет, предложить ближайшее время в том же заведении."""
    errors, venue, d = validate_request(gmap_id, booking_date, booking_time, party_size)
    if errors:
        return {"available": False, "errors": errors, "demo": True, "note": DEMO_NOTE}
    with _transaction() as con:
        free = free_seats(con, gmap_id, booking_date, booking_time)
        alternatives = []
        if free < party_size:
            asked = datetime.strptime(booking_time, "%H:%M")
            for slot in sorted(all_slots(), key=lambda s: abs(datetime.strptime(s, "%H:%M") - asked)):
                delta = abs(datetime.strptime(slot, "%H:%M") - asked)
                if slot != booking_time and _valid_slot(d, slot) and delta <= timedelta(hours=ALT_WINDOW_HOURS) \
                        and free_seats(con, gmap_id, booking_date, slot) >= party_size:
                    alternatives.append(slot)
                if len(alternatives) == 4:
                    break
    result = {"gmap_id": gmap_id, "venue_name": venue["name"], "date": booking_date,
              "time": booking_time, "party_size": party_size,
              "available": free >= party_size, "free_seats": max(free, 0),
              "alternative_times": alternatives, "demo": True, "note": DEMO_NOTE}
    if not venue["dohmh_reliable"]:
        result["warning"] = "Нет надежного сопоставления с DOHMH: заведение могло закрыться."
    if not result["available"] and not alternatives:
        result["hint"] = ("В этом заведении нет мест в пределах 2 часов. Можно поискать другое "
                          "заведение с теми же условиями пользователя (search_venues).")
    return result


# ---------------------------------------------------------------- бронирование и отмена

def idempotency_key(gmap_id, booking_date, booking_time, party_size, guest_name):
    raw = json.dumps([gmap_id, booking_date, booking_time, party_size, guest_name.strip().lower()], ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _existing_booking(con, gmap_id, booking_date, booking_time, party_size, guest_name):
    # Поиск по самим параметрам сохраняет совместимость со старыми ключами.
    return con.execute("""SELECT booking_id FROM bookings WHERE gmap_id = ? AND booking_date = ?
        AND booking_time = ? AND party_size = ? AND lower(trim(guest_name)) = lower(?)
        AND status = 'confirmed' ORDER BY booking_id LIMIT 1""",
        [gmap_id, booking_date, booking_time, party_size, guest_name.strip()]).fetchone()


def create_booking(gmap_id, booking_date, booking_time, party_size, guest_name):
    params = {"gmap_id": gmap_id, "date": booking_date, "time": booking_time,
              "party_size": party_size, "guest_name": guest_name}
    errors, venue, d = validate_request(gmap_id, booking_date, booking_time, party_size, guest_name)
    if errors:
        log_event("rejected_validation", details={**params, "errors": errors})
        return {"status": "rejected", "errors": errors, "demo": True, "note": DEMO_NOTE}

    key = idempotency_key(gmap_id, booking_date, booking_time, party_size, guest_name)
    with _transaction() as con:
        existing = _existing_booking(con, gmap_id, booking_date, booking_time, party_size, guest_name)
        if existing:
            booking_id = existing[0]
            event, result = "duplicate", {"status": "already_exists", "booking_id": booking_id,
                                          "message": "Такая бронь уже есть, новая не создана."}
        elif free_seats(con, gmap_id, booking_date, booking_time) < party_size:
            booking_id = None
            event, result = "rejected_no_seats", {"status": "rejected",
                                                  "errors": ["На это время мест уже нет"]}
        else:
            number = con.execute("SELECT COALESCE(MAX(TRY_CAST(substr(booking_id, 6) AS BIGINT)), 0) FROM bookings").fetchone()[0] + 1
            booking_id = f"DEMO-{number:05d}"
            con.execute("INSERT INTO bookings VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'confirmed', ?, NULL, TRUE)",
                        [booking_id, key, gmap_id, venue["name"], d, booking_time, party_size,
                         guest_name.strip(), datetime.now()])
            event, result = "created", {"status": "confirmed", "booking_id": booking_id}
        _log(con, event, booking_id, params)
    return {**result, **params, "venue_name": venue["name"], "address": venue["address"],
            "demo": True, "note": DEMO_NOTE}


def _valid_booking_id(booking_id):
    return isinstance(booking_id, str) and re.fullmatch(r"DEMO-[0-9]{5,19}", booking_id) is not None


def cancel(booking_id):
    if not _valid_booking_id(booking_id):
        log_event("rejected_validation", details={"operation": "cancel"})
        return {"status": "rejected", "errors": ["Некорректный номер брони"], "demo": True, "note": DEMO_NOTE}
    with _transaction() as con:
        row = con.execute("SELECT status FROM bookings WHERE booking_id = ?", [booking_id]).fetchone()
        if row is None:
            result = {"status": "not_found", "message": f"Брони {booking_id} нет"}
        elif row[0] == "cancelled":
            result = {"status": "already_cancelled", "message": "Бронь уже была отменена"}
        else:
            con.execute("UPDATE bookings SET status = 'cancelled', cancelled_at = ? WHERE booking_id = ?",
                        [datetime.now(), booking_id])
            result = {"status": "cancelled", "message": "Бронь отменена (запись сохранена в истории)"}
        _log(con, "cancel_" + result["status"], booking_id)
    return {"booking_id": booking_id, **result, "demo": True, "note": DEMO_NOTE}


def precheck(tool_name, params):
    """Проверка ДО запроса подтверждения: не спрашиваем человека об операции, которая
    заведомо не пройдет. Возвращает список ошибок (пустой - можно спрашивать)."""
    if not isinstance(params, dict):
        return ["Некорректные параметры операции"]
    if tool_name == "cancel_booking":
        if not _valid_booking_id(params.get("booking_id")):
            return ["Некорректный номер брони"]
        with _transaction() as con:
            row = con.execute("SELECT status FROM bookings WHERE booking_id = ?", [params["booking_id"]]).fetchone()
        if row is None:
            return [f"Брони {params['booking_id']} нет"]
        return ["Бронь уже отменена"] if row[0] == "cancelled" else []
    if tool_name != "book_table":
        return ["Неизвестная операция"]
    party = params.get("party_size")
    # operation_params() передает каноническое строковое представление целого числа.
    if isinstance(party, str) and re.fullmatch(r"[1-9][0-9]?", party):
        party = int(party)
    args = (params.get("gmap_id"), params.get("date"), params.get("time"), party, params.get("guest_name"))
    errors, _, _ = validate_request(*args)
    if errors:
        return errors
    with _transaction() as con:
        if _existing_booking(con, *args):
            return []
        if free_seats(con, *args[:3]) < party:
            return ["На это время мест нет, сначала проверьте check_availability"]
    return []


def list_all(guest_name=None, include_cancelled=False):
    if type(include_cancelled) is not bool or (guest_name is not None and (not isinstance(guest_name, str) or not 1 <= len(guest_name.strip()) <= 60)):
        return {"error": "Некорректные параметры списка броней", "demo": True, "note": DEMO_NOTE}
    sql = ("SELECT booking_id, venue_name, gmap_id, CAST(booking_date AS VARCHAR) AS date, "
           "booking_time AS time, party_size, guest_name, status, demo FROM bookings WHERE 1 = 1")
    params = []
    if guest_name:
        sql += " AND lower(guest_name) = lower(?)"
        params.append(guest_name.strip())
    if not include_cancelled:
        sql += " AND status = 'confirmed'"
    with _transaction() as con:
        rows = con.execute(sql + " ORDER BY booking_date, booking_time, booking_id", params).df()
    return {"bookings": rows.to_dict(orient="records"), "demo": True, "note": DEMO_NOTE}
