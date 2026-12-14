"""
Защита файловой системы: запись разрешена только в папку outputs/.
"""

import re
from pathlib import Path
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
# Определение разрешенных форматов
ALLOWED_FORMATS = {"csv", "json"}
# Зарезервированные имена устройств Windows
RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    "COM1", "COM2", "COM3", "COM4", "COM5",
    "COM6", "COM7", "COM8", "COM9",
    "LPT1", "LPT2", "LPT3", "LPT4", "LPT5",
    "LPT6", "LPT7", "LPT8", "LPT9"
}
# Функция принимает два параметра и возвращает проверенный файловый путь.
# file_name: тип - str, Назначение: Имя сохраняемого файла
# file_format: тип - str, Назначение: Формат сохраняемого файла
# Возвращаемое значение: тип - 	Path, Назначение: Безопасный абсолютный путь
def safe_output_path(file_name: str, file_format: str) -> Path:
    """Вернуть безопасный путь внутри outputs/ или вызвать ошибку.
    Запрещены: папки в имени (../, C:/, /etc), необычные символы, другие расширения."""
    # Нормализация формата файла
    file_format = file_format.strip().lower()
    # Проверка формата файла
    if file_format not in ALLOWED_FORMATS:
        raise ValueError(f"Формат {file_format} не разрешен. Разрешены: csv, json")
    name = Path(file_name)
    stem = name.stem
    # Проверка соответствия расширения формату
    if name.suffix and name.suffix.lower() != "." + file_format:
        raise ValueError(f"Расширение {name.suffix} не совпадает с форматом {file_format}")
    # Проверка имени файла и защита от Path Traversal
    if file_name != name.name or not re.fullmatch(r"[A-Za-z0-9_\-]{1,60}", stem):
        raise ValueError("Имя файла должно быть простым: латиница, цифры, _ и -, без папок")
    # Проверка зарезервированных имен Windows
    if stem.upper() in RESERVED_NAMES:
        raise ValueError("Использование зарезервированных имен Windows запрещено")
    # Проверка разрешенной директории
    if OUTPUT_DIR.is_symlink() or OUTPUT_DIR.is_junction():
        raise ValueError("Папка outputs не должна быть ссылкой")
    # Формирование пути к файлу
    candidate = OUTPUT_DIR / f"{stem}.{file_format}"
    # Запрет записи через символическую ссылку
    if candidate.is_symlink():
        raise ValueError("Запись через символические ссылки запрещена")
    # Получение абсолютного разрешенного пути
    path = candidate.resolve()
    # Проверка родительской директории
    if path.parent != OUTPUT_DIR.resolve():
        raise ValueError("Запись разрешена только в папку outputs")
    # Проверка, что путь не указывает на директорию
    if path.is_dir():
        raise ValueError("Указанное имя соответствует директории, а не файлу")
    return path
