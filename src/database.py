"""
Подключение к базе DuckDB.

База открывается только для чтения: агент не может ничего изменить или удалить.
Модель никогда не пишет SQL сама - все запросы заранее написаны в tools.py.
"""

import os
from pathlib import Path
import duckdb
from dotenv import load_dotenv
# Определение пути к базе данных
# Определяем корневую папку проекта
PROJECT_DIR = Path(__file__).resolve().parent.parent
# Загружаем настройки из .env
load_dotenv(PROJECT_DIR / ".env")
# Определяем режим работы с базой данных
DB_MODE = os.getenv("DB_MODE", "demo").strip().lower()
# Проверяем допустимость выбранного режима
if DB_MODE not in ("demo", "real"):
    raise ValueError(f"Недопустимый DB_MODE: {DB_MODE}. Допустимые значения: demo, real")
# Выбираем соответствующую базу данных
DB_PATH = PROJECT_DIR / "data" / ("nyc_food_demo.duckdb" if DB_MODE == "demo"  else "nyc_food.duckdb")
# Функция подключения к базе данных get_connection()
_connection = None
def get_connection():
    """Одно соединение на весь запуск, режим read_only."""
    global _connection
    if _connection is None:
        if not DB_PATH.exists():
            command = (
                "python scripts/prepare_data.py demo_source"
                if DB_MODE == "demo"
                else "python scripts/prepare_data.py C:/GP_Projects"
            )
            raise FileNotFoundError(f"Нет базы {DB_PATH}. Сначала выполните: {command}")
        _connection = duckdb.connect(str(DB_PATH), read_only=True)
    return _connection
# Функция выполнения SQL-запросов query()
# Получение курсора: Подготовка отдельного объекта для выполнения запроса
# Выполнение SQL: Получение необходимых данных
# Преобразование в DataFrame: Представление результата в pandas
# Обработка пропущенных значений: Замена NaN и других пропусков на None
# Преобразование в словари: Подготовка результата для инструментов агента
def query(sql, params=None):
    """Возвращает JSON-совместимые значения без промежуточного DataFrame."""
    from datetime import date, datetime, time
    from decimal import Decimal
    from math import isfinite

    def convert(value):
        if isinstance(value, (date, datetime, time)):
            return value.isoformat()
        if isinstance(value, Decimal):
            value = float(value)
        if isinstance(value, float) and not isfinite(value):
            return None
        if isinstance(value, (list, tuple)):
            return [convert(item) for item in value]
        if isinstance(value, dict):
            return {key: convert(item) for key, item in value.items()}
        return value

    cursor = get_connection().cursor()
    try:
        cursor.execute(sql, params or [])
        columns = [column[0] for column in cursor.description]
        return [dict(zip(columns, map(convert, row))) for row in cursor.fetchall()]
    finally:
        cursor.close()
# Закрытие основного подключения к базе данных
def close_connection():
    """Закрыть подключение к DuckDB и сбросить его состояние."""
    global _connection
    if _connection is not None:
        _connection.close()
        _connection = None
