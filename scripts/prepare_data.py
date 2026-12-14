"""
Шаг 1. Сборка базы агента data/nyc_food.duckdb из готовых результатов D2-D6.

Новых моделей здесь не обучаем: только копируем и связываем готовые таблицы по gmap_id.

Запуск (из папки проекта):
    python scripts/prepare_data.py C:/GP_Projects

C:/GP_Projects - папка, где лежат файлы исследования (та же, где запускались ноутбуки).
Если папку не указать, берется значение SOURCE_DIR из файла .env.
"""

import os # Получение значений переменных окружения
import sys # Получение аргументов командной строки и завершение программы
from pathlib import Path # Работа с путями к файлам и папкам
import duckdb # Создание базы данных и выполнение SQL-запросов
import pandas as pd
from dotenv import load_dotenv # Загрузка настроек из файла .env
# Определение корневой папки проекта
PROJECT_DIR = Path(__file__).resolve().parent.parent
# Добавление корневой папки проекта в пути поиска модулей Python
sys.path.insert(0, str(PROJECT_DIR))
# Импорт параметров модели ранжирования
from src.ranking_config import (MIN_GROUP_MENTIONS, RATING_SMOOTHING_M, LOW_REVIEW_COUNT_THRESHOLD)

# Загрузка переменных окружения
load_dotenv(PROJECT_DIR / ".env")
# Определение источника данных
if len(sys.argv) > 1:
    SOURCE_DIR = Path(sys.argv[1])
else:
    SOURCE_DIR = Path(os.getenv("SOURCE_DIR", "C:/GP_Projects")) # определяет папку, в которой хранятся реальные результаты моего исследования
# Определяем, используются ли демонстрационные данные
IS_DEMO = SOURCE_DIR.resolve() == (PROJECT_DIR / "demo_source").resolve()
# Разделяем демонстрационную и реальную базы данных
DB_PATH = PROJECT_DIR / "data" / ("nyc_food_demo.duckdb" if IS_DEMO else "nyc_food.duckdb")
# Папка с результатами классификации D2 (как в ноутбуках D5 и D6)
SVM_DIR = Path(os.getenv("D5_SVM_DIR", "reviews_processed/ml_data/svm_full_corpus"))
# если путь относительный, добавляем к нему путь к источнику данных
# при работе с демонстрационными и реальными данными будут использоваться разные папки
if not SVM_DIR.is_absolute():
    SVM_DIR = SOURCE_DIR / SVM_DIR

# Какие файлы нужны и откуда они
# Формирование словаря исходных файлов
FILES = {
    "base": SOURCE_DIR / "nyc_food_classified_v2.parquet",        # карточки Google (D3)
    "d4": SOURCE_DIR / "D4_NYC_integrated_30628.csv",              # типы V4 и DOHMH (D4)
    "d6_venue": SOURCE_DIR / "D6_venue_sentiment.parquet",         # тональность и сегмент D5 (D6)
    "d6_reliability": SOURCE_DIR / "D6_sentiment_reliability.parquet",
    "d6_mentions": SOURCE_DIR / "D6_mention_sentiment.parquet",    # тональность отзыв x группа (D6)
    "dictionary": SOURCE_DIR / "5_attribute_dictionary_v6.xlsx",   # названия 136 характеристик (D2)
    "attributes": SVM_DIR.parent / "attribute_reliability.parquet",  # группы и качество классификатора (D2)
    "reviews_dir": SVM_DIR / "reviews",                            # тексты отзывов (D2)
    "labels_dir": SVM_DIR / "labels",                              # отзыв x характеристика (D2)
}

# Ценовая категория в исходных данных записана словами
PRICE_LEVELS = {"Недорого": 1, "Средняя цена": 2, "Дорого": 3, "Очень дорого": 4}
# Справочник кластеров
CLUSTER_NAMES = {1: "К1 Ресторанный визит", 2: "К2 Продукт и ассортимент", 3: "К3 Досуг",
                 4: "К4 Доставка и навынос", 5: "К5 Сетевой функциональный сервис"}
# Вспомогательные функции
# Назначение функции: предварительная проверка наличия всех необходимых источников данных
def check_files():
    """Проверяем, что все файлы на месте, и печатаем понятный список отсутствующих."""
    missing = [f"{key}: {path}" for key, path in FILES.items() if not path.exists()]
    if missing:
        print("Не найдены файлы:")
        for line in missing:
            print("   ", line)
        print("Скопируйте их в папку", SOURCE_DIR, "или укажите другую папку при запуске.")
        sys.exit(1)
    print("Все исходные файлы найдены в", SOURCE_DIR)
# функция для преобразования путей к файлам
def p(path):
    """Путь в виде, понятном DuckDB (прямые слэши работают и в Windows)."""
    return Path(path).as_posix()
# Функция для запросов-проверок
def fetch(con, sql):
    """Выполнить запрос и сразу забрать весь результат.
    con.sql() не оставляет на соединении незавершенный результат, поэтому после него
    можно спокойно вызывать con.register() и con.execute()."""
    return con.sql(sql).fetchall()
# Функция взаимодействия Python с DuckDB
# con:	Объект подключения к DuckDB (Connection)
# parquet_path:	Путь к файлу Parquet
# wanted: Список столбцов, которые мы хотим загрузить
def existing_columns(con, parquet_path, wanted):
    """Оставляем только те столбцы, которые действительно есть в файле."""
    cols = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{p(parquet_path)}')").df()["column_name"].tolist()
    return [c for c in wanted if c in cols]
# Формирование таблицы заведений build_venues()
# Определение функции и выбор столбцов
# Из исходной таблицы выбираются 11 признаков
def build_venues(con):
    """Таблица venues: одна строка = одно заведение."""
    base_cols = existing_columns(con, FILES["base"], [
        "gmap_id", "name", "address", "latitude", "longitude", "avg_rating", "num_of_reviews",
        "price", "BoroName", "cuisine", "url"])
    # Создание временной таблицы base
    con.execute(f"CREATE OR REPLACE TEMP TABLE base AS SELECT {', '.join(base_cols)} "
                f"FROM read_parquet('{p(FILES['base'])}')")
    # Загрузка результатов D4
    # D4: тип V4 и результат сопоставления с DOHMH
    d4 = pd.read_csv(FILES["d4"], dtype={"gmap_id": str, "dohmh_confirmed_camis": str}, low_memory=False,
                     usecols=lambda c: c in ["gmap_id", "primary_type", "v3_match_status",
                                             "dohmh_unique_candidate", "dohmh_confirmed_camis",
                                             "v3_last_inspection_date"])
    con.register("d4", d4) # Регистрация DataFrame в DuckDB
    # Проверяем уникальность идентификаторов заведений
    for table_name in ["base", "d4"]:
        total, unique_ids = fetch(con, f"""
            SELECT COUNT(*), COUNT(DISTINCT gmap_id)
            FROM {table_name}
        """)[0]
        if total != unique_ids:
            raise ValueError(
                f"Таблица {table_name}: обнаружены дубли "
                f"или пропущенные gmap_id. "
                f"Строк: {total}, уникальных ID: {unique_ids}"
            )
    # Проверяем совпадение идентификаторов D3 и D4
    missing_in_d4 = fetch(con, """
        SELECT COUNT(*)
        FROM base
        WHERE gmap_id NOT IN (SELECT gmap_id FROM d4)
    """)[0][0]
    missing_in_base = fetch(con, """
        SELECT COUNT(*)
        FROM d4
        WHERE gmap_id NOT IN (SELECT gmap_id FROM base)
    """)[0][0]
    # D4 - отфильтрованная часть D3: каждое заведение D4 должно быть в D3,
    # а заведения D3, исключенные на этапе D4, в базу агента не попадают
    if missing_in_base:
        raise ValueError(f"В D4 есть {missing_in_base} заведений, которых нет в D3")
    expected_excluded = 0 if IS_DEMO else 801
    if missing_in_d4 != expected_excluded:
        raise ValueError(f"Исключено на этапе D4: ожидалось {expected_excluded}, получено {missing_in_d4}")
    print(f"   Заведений D3, исключенных на этапе D4: {missing_in_d4}")
    print("   Проверка идентификаторов D3 и D4 пройдена")
    # Регистрация справочника ценовых категорий
    con.register("price_levels", pd.DataFrame({"price": list(PRICE_LEVELS), "price_level": list(PRICE_LEVELS.values())}))
    # Объединение таблиц и создание venues
    con.execute(f"""
        CREATE OR REPLACE TABLE venues AS
        SELECT b.*,
               pl.price_level,                              -- 1 Недорого ... 4 Очень дорого
               d4.primary_type,
               d4.v3_match_status AS dohmh_match_status,
               coalesce(CAST(d4.dohmh_unique_candidate AS BOOLEAN), FALSE) AS dohmh_reliable,
               d4.dohmh_confirmed_camis AS camis,
               d4.v3_last_inspection_date AS last_inspection_date,
               c.cluster AS cluster_id
        FROM base b
        INNER JOIN d4 ON b.gmap_id = d4.gmap_id
        LEFT JOIN price_levels pl ON b.price = pl.price
        LEFT JOIN (SELECT gmap_id, any_value(cluster) AS cluster
                   FROM read_parquet('{p(FILES['d6_venue'])}') GROUP BY gmap_id) c ON b.gmap_id = c.gmap_id
    """)
    names = pd.DataFrame({"cluster_id": list(CLUSTER_NAMES), "cluster_name": list(CLUSTER_NAMES.values())})
    con.register("cluster_names", names)
    con.execute("""
        CREATE OR REPLACE TABLE venues AS
        SELECT v.*, n.cluster_name FROM venues v LEFT JOIN cluster_names n USING (cluster_id)
    """)

def build_adjusted_ratings(con):
    """Расчет сглаженных рейтингов модели B2.
    Априорное среднее рассчитывается по типу заведения V4 на полной совокупности заведений таблицы venues.
    Результаты:
        rating_prior_mean - средний рейтинг типа V4;
        rating_adjusted - сглаженный рейтинг B2;
        low_review_count - признак малого числа отзывов.
    При отсутствии рейтинга или положительного числа отзывов
    сглаженный рейтинг не рассчитывается.
    """
    print("\nРасчет сглаженных рейтингов B2...")

    # Проверка исходных данных
    invalid_count = fetch(con, """
        SELECT COUNT(*)
        FROM venues
        WHERE primary_type IS NULL
           OR TRIM(primary_type) = ''
           OR (avg_rating IS NOT NULL AND (NOT isfinite(avg_rating) OR avg_rating NOT BETWEEN 1 AND 5))
           OR (num_of_reviews IS NOT NULL AND (NOT isfinite(num_of_reviews) OR num_of_reviews < 0 OR num_of_reviews <> FLOOR(num_of_reviews)))
    """)[0][0]
    if invalid_count:
        raise ValueError(f"Некорректных записей для модели B2: {invalid_count}")
    # Удаление ранее рассчитанных полей при повторном вызове функции
    for column in ("rating_prior_mean", "rating_adjusted", "low_review_count"):
        con.execute(f"ALTER TABLE venues DROP COLUMN IF EXISTS {column}")
    # Расчет априорных средних и сглаженных рейтингов
    con.execute(f"""
        CREATE OR REPLACE TABLE venues AS
        WITH type_priors AS (
            SELECT primary_type, AVG(CAST(avg_rating AS DOUBLE)) AS rating_prior_mean
            FROM venues
            GROUP BY primary_type
        )
        SELECT v.*, p.rating_prior_mean,
            CASE
                WHEN v.avg_rating IS NOT NULL
                 AND v.num_of_reviews > 0
                 AND p.rating_prior_mean IS NOT NULL
                THEN (
                    CAST(v.num_of_reviews AS DOUBLE) * CAST(v.avg_rating AS DOUBLE) + {RATING_SMOOTHING_M} * p.rating_prior_mean
                ) / (CAST(v.num_of_reviews AS DOUBLE) + {RATING_SMOOTHING_M})
                ELSE NULL
            END AS rating_adjusted,
            CASE
                WHEN v.num_of_reviews IS NULL THEN NULL
                ELSE v.num_of_reviews < {LOW_REVIEW_COUNT_THRESHOLD}
            END AS low_review_count
        FROM venues AS v
        LEFT JOIN type_priors AS p USING (primary_type)
    """)
    # Контроль количества рассчитанных рейтингов
    total, calculated, low_count = fetch(con, """
        SELECT COUNT(*), COUNT(rating_adjusted), COUNT(*) FILTER (WHERE low_review_count)
        FROM venues
    """)[0]
    print(f"   Сила сглаживания m: {RATING_SMOOTHING_M}")
    print(f"   Всего заведений: {total}")
    print(f"   Рассчитано рейтингов B2: {calculated}")
    print(f"   Без рейтинга B2: {total - calculated}")
    print(f"   Заведений с малым числом отзывов: {low_count}")
# Формирование таблиц тональности build_sentiment()
def build_sentiment(con):
    """Формирование таблиц sentiment и groups.
    sentiment: Исходные количественные оценки тональности D6, глобальные процентили и размеры референтных выборок
    groups: Справочник 15 тематических групп и их надежность
    Процентили рассчитываются только по заведениям, имеющим не менее MIN_GROUP_MENTIONS упоминаний группы
    Метод расчета соответствует:  pandas.rank(pct=True, method="average").
    При недостаточном количестве упоминаний percentile_global сохраняется как NULL.
    """
    # Загрузка исходных показателей D6
    con.execute(f"""
        CREATE OR REPLACE TABLE sentiment AS
        SELECT gmap_id, group_code, group_name, n AS mentions, n_pos, n_neg, balance_eb, share_pos_eb, share_neg_eb
        FROM read_parquet('{p(FILES["d6_venue"])}')
    """)
    # Проверка исходных данных для ранжирования
    invalid_count = fetch(con, """
        SELECT COUNT(*)
        FROM sentiment
        WHERE gmap_id IS NULL OR group_code IS NULL OR mentions IS NULL OR mentions < 0 OR balance_eb IS NULL OR NOT isfinite(balance_eb)
           OR balance_eb < -1
           OR balance_eb > 1
    """)[0][0]
    if invalid_count:
        raise ValueError(f"Некорректных записей D6: {invalid_count}")
    # Расчет глобальных процентилей
    con.execute(f"""
        CREATE OR REPLACE TABLE sentiment AS
        WITH eligible AS (
            SELECT gmap_id, group_code, balance_eb,
                RANK() OVER (PARTITION BY group_code ORDER BY balance_eb) AS min_rank,
                COUNT(*) OVER (PARTITION BY group_code, balance_eb) AS tie_count,
                COUNT(*) OVER (PARTITION BY group_code) AS reference_size
            FROM sentiment
            WHERE mentions >= {MIN_GROUP_MENTIONS}
            ),
        percentiles AS (
            SELECT gmap_id, group_code, (min_rank + (tie_count - 1) / 2.0) / reference_size AS percentile_global
            FROM eligible
        ),
        reference_counts AS (
            SELECT group_code, COUNT(*) AS reference_size
            FROM eligible
            GROUP BY group_code
        )
        SELECT s.*, p.percentile_global, COALESCE(r.reference_size, 0) AS reference_size
        FROM sentiment AS s
        LEFT JOIN percentiles AS p USING (gmap_id, group_code)
        LEFT JOIN reference_counts AS r USING (group_code)
    """)
    # Формирование справочника тематических групп
    con.execute(f"""
        CREATE OR REPLACE TABLE groups AS
        SELECT s.group_code, any_value(s.group_name) AS group_name, r.reliability, r.reliability >= 0.70 AS reliable
        FROM sentiment AS s
        LEFT JOIN (
            SELECT group_code, avg(reliability) AS reliability
            FROM read_parquet('{p(FILES["d6_reliability"])}')
            WHERE measure = 'balance'
            GROUP BY group_code) AS r USING (group_code)
        GROUP BY s.group_code, r.reliability
        ORDER BY s.group_code
    """)
# Формирование справочника характеристик build_attributes()
def build_attributes(con):
    """Таблица attributes: 136 характеристик = названия из словаря + группа и качество из D2."""
    # Загрузка словаря характеристик
    names = pd.read_excel(FILES["dictionary"], sheet_name="Словарь v3")
    names = names[["attribute_id_v3", "Название RU (согласовано)", "Название EN (источник)", "Определение (источник)"]]
    names.columns = ["attribute_id", "attribute_name", "attribute_name_en", "definition"]
    # Загрузка результатов оценки качества классификаторов
    quality = pd.read_parquet(FILES["attributes"])[["attribute_id", "Аналитическая группа", "Надежная характеристика", "F1"]]
    quality.columns = ["attribute_id", "group_name", "reliable_attribute", "f1"]
    # validate="one_to_one": Параметр требует, чтобы ключ объединения был уникальным в обеих таблицах
    table = quality.merge(names, on="attribute_id", how="left", validate="one_to_one")
    if table["attribute_name"].isna().any():
        print("Внимание: нет названий для", table.loc[table["attribute_name"].isna(), "attribute_id"].tolist()) # Получение списка проблемных характеристик
    # Регистрация объединенного DataFrame
    con.register("attrs", table)
    con.execute("""
        CREATE OR REPLACE TABLE attributes AS
        SELECT a.attribute_id, a.attribute_name, a.attribute_name_en, a.definition, a.group_name, g.group_code, a.reliable_attribute, round(a.f1, 3) AS f1
        FROM attrs a LEFT JOIN groups g USING (group_name)
        ORDER BY a.attribute_id
    """)
# Формирование таблиц отзывов build_reviews()
def build_reviews(con):
    """Таблицы reviews, review_attributes, review_groups. Берем отзывы только заведений из venues."""
    con.execute(f"""
        CREATE OR REPLACE TABLE reviews AS
        SELECT r.corpus_row_id AS review_id, r.gmap_id, r.time, r.rating, r.text_for_nlp AS text
        FROM read_parquet('{p(FILES['reviews_dir'])}/*.parquet') r
        WHERE r.gmap_id IN (SELECT gmap_id FROM venues)
        ORDER BY r.gmap_id                      -- сортировка ускоряет поиск отзывов заведения
    """)
    con.execute(f"""
        CREATE OR REPLACE TABLE review_attributes AS
        SELECT DISTINCT corpus_row_id AS review_id, attribute_id
        FROM read_parquet('{p(FILES['labels_dir'])}/*.parquet')
        WHERE corpus_row_id IN (SELECT review_id FROM reviews)
    """)
    con.execute(f"""
    CREATE OR REPLACE TABLE review_groups AS
    SELECT corpus_row_id AS review_id, group_code, label
    FROM read_parquet('{p(FILES['d6_mentions'])}')
    WHERE corpus_row_id IN (SELECT review_id FROM reviews)
    """)
# Проверка корректности глобальных процентилей D6
def validate_percentiles(con):
    """Проверка процентилей и референтных выборок модели M3."""
    print("\nПроверка глобальных процентилей D6...")
    checks = [("Отсутствие процентилей при недостаточном количестве упоминаний",
            f"""
            SELECT COUNT(*)
            FROM sentiment
            WHERE mentions < {MIN_GROUP_MENTIONS} AND percentile_global IS NOT NULL
            """
        ),
        ("Наличие процентилей при достаточном количестве упоминаний",
            f"""
            SELECT COUNT(*)
            FROM sentiment
            WHERE mentions >= {MIN_GROUP_MENTIONS} AND percentile_global IS NULL
            """
        ),
        ("Допустимый диапазон процентилей",
            """
            SELECT COUNT(*)
            FROM sentiment
            WHERE percentile_global IS NOT NULL AND (NOT isfinite(percentile_global) OR percentile_global <= 0 OR percentile_global > 1)
            """
        ),
        ("Допустимые размеры референтных выборок",
            """
            SELECT COUNT(*)
            FROM sentiment
            WHERE reference_size IS NULL OR reference_size < 0
            """
        ),
        ("Соответствие размеров референтных выборок",
            f"""
            WITH expected AS (
                SELECT group_code, COUNT(*) FILTER (WHERE mentions >= {MIN_GROUP_MENTIONS}) AS expected_size
                FROM sentiment
                GROUP BY group_code
            )
            SELECT COUNT(*)
            FROM sentiment AS s
            JOIN expected AS e USING (group_code)
            WHERE s.reference_size IS DISTINCT FROM e.expected_size
            """
        ),
        (
            "Одинаковые процентили при одинаковых балансах",
            """
            SELECT COUNT(*)
            FROM (
                SELECT group_code, balance_eb
                FROM sentiment
                WHERE percentile_global IS NOT NULL
                GROUP BY group_code, balance_eb
                HAVING COUNT(DISTINCT percentile_global) > 1
            ) AS violations
            """
        ),
        (
            "Монотонность процентилей",
            """
            WITH ordered AS (
                SELECT group_code, balance_eb, percentile_global, LAG(percentile_global) OVER (PARTITION BY group_code
                        ORDER BY balance_eb, gmap_id) AS previous_percentile
                FROM sentiment
                WHERE percentile_global IS NOT NULL
            )
            SELECT COUNT(*)
            FROM ordered
            WHERE percentile_global < previous_percentile
            """
        ),
        (
            "Корректность суммы процентилей",
            """
            SELECT COUNT(*)
            FROM (
                SELECT group_code, COUNT(*) AS n, SUM(percentile_global) AS actual_sum
                FROM sentiment
                WHERE percentile_global IS NOT NULL
                GROUP BY group_code
                HAVING ABS(actual_sum - (n + 1) / 2.0) > 1e-8 * n
            ) AS violations
            """
        )
    ]
    # Выполнение проверок
    for description, sql in checks:
        invalid = fetch(con, sql)[0][0]
        if invalid:
            raise ValueError(
                f"{description}: обнаружено нарушений: {invalid}"
            )
        print(f"   OK: {description}")
    print("   Все проверки глобальных процентилей пройдены")

def validate_adjusted_ratings(con):
    """Проверка корректности сглаженных рейтингов B2."""
    print("\nПроверка сглаженных рейтингов B2...")

    checks = [
        (
            "Допустимый диапазон априорных средних",
            """
            SELECT COUNT(*) FROM venues
            WHERE rating_prior_mean IS NOT NULL
              AND (NOT isfinite(rating_prior_mean)
                   OR rating_prior_mean NOT BETWEEN 1 AND 5)
            """
        ),
        (
            "Корректность априорных средних",
            """
            WITH expected AS (
                SELECT primary_type, AVG(CAST(avg_rating AS DOUBLE)) AS expected_mean
                FROM venues GROUP BY primary_type
            )
            SELECT COUNT(*) FROM venues AS v
            JOIN expected AS e USING (primary_type)
            WHERE (v.rating_prior_mean IS NULL) <> (e.expected_mean IS NULL)
               OR ABS(v.rating_prior_mean - e.expected_mean) > 1e-10
            """
        ),
        (
            "Отсутствие рейтинга при недостаточных данных",
            """
            SELECT COUNT(*) FROM venues
            WHERE (avg_rating IS NULL OR num_of_reviews IS NULL OR num_of_reviews = 0)
              AND rating_adjusted IS NOT NULL
            """
        ),
        (
            "Наличие рейтинга при достаточных данных",
            """
            SELECT COUNT(*) FROM venues
            WHERE avg_rating IS NOT NULL AND num_of_reviews > 0
              AND rating_adjusted IS NULL
            """
        ),
        (
            "Допустимый диапазон сглаженных рейтингов",
            """
            SELECT COUNT(*) FROM venues
            WHERE rating_adjusted IS NOT NULL
              AND (NOT isfinite(rating_adjusted)
                   OR rating_adjusted < 1 - 1e-10
                   OR rating_adjusted > 5 + 1e-10)
            """
        ),
        (
            "Соответствие формуле сглаживания",
            f"""
            SELECT COUNT(*) FROM venues
            WHERE rating_adjusted IS NOT NULL
              AND (rating_prior_mean IS NULL
                   OR ABS(rating_adjusted - (
                       CAST(num_of_reviews AS DOUBLE) * CAST(avg_rating AS DOUBLE)
                       + {RATING_SMOOTHING_M} * rating_prior_mean
                   ) / (CAST(num_of_reviews AS DOUBLE) + {RATING_SMOOTHING_M})) > 1e-10)
            """
        ),
        (
            "Корректность направления сглаживания",
            """
            SELECT COUNT(*) FROM venues
            WHERE rating_adjusted IS NOT NULL
              AND (rating_adjusted < LEAST(avg_rating, rating_prior_mean) - 1e-10
                   OR rating_adjusted > GREATEST(avg_rating, rating_prior_mean) + 1e-10)
            """
        ),
        (
            "Корректность признака малого числа отзывов",
            f"""
            SELECT COUNT(*) FROM venues
            WHERE low_review_count IS DISTINCT FROM (num_of_reviews < {LOW_REVIEW_COUNT_THRESHOLD})
            """
        )
    ]
    for description, sql in checks:
        invalid = fetch(con, sql)[0][0]
        if invalid:
            raise ValueError(f"{description}: обнаружено нарушений: {invalid}")
        print(f"OK: {description}")
    print("Все проверки сглаженных рейтингов пройдены")

# Автоматическая проверка корректности базы данных
def validate_database(con):
    print("\nПроверка целостности базы данных...")
    expected_counts = {"venues": 60 if IS_DEMO else 30628,
        "groups": 15,
        "attributes": 5 if IS_DEMO else 136,
        "sentiment": 750 if IS_DEMO else 316245}
    if IS_DEMO:
        expected_counts.update({"reviews": 600, "review_attributes": 600, "review_groups": 600})
    for table, expected in expected_counts.items():
        actual = fetch(con, f"SELECT COUNT(*) FROM {table}")[0][0]
        if actual != expected:
            raise ValueError(f"Таблица {table}: ожидалось {expected}, получено {actual}")
    # Проверяем уникальность ключей итоговых таблиц
    unique_keys = {
        "venues": "gmap_id",
        "groups": "group_code",
        "attributes": "attribute_id",
        "reviews": "review_id"
    }
    for table, key in unique_keys.items():
        total, unique_count = fetch(con, f"""
            SELECT COUNT(*), COUNT(DISTINCT {key})
            FROM {table}
        """)[0]
        if total != unique_count:
            raise ValueError(f"Таблица {table}: обнаружены дубли или пропущенные значения {key}")
    # Проверяем уникальность составных ключей
    composite_keys = {
        "sentiment": "gmap_id, group_code",
        "review_attributes": "review_id, attribute_id",
        "review_groups": "review_id, group_code"
    }
    for table, keys in composite_keys.items():
        duplicates = fetch(con, f"""
            SELECT COUNT(*)
            FROM (
                SELECT {keys}
                FROM {table}
                GROUP BY {keys}
                HAVING COUNT(*) > 1
            ) AS duplicates
        """)[0][0]
        if duplicates:
            raise ValueError(f"Таблица {table}: обнаружено {duplicates} повторяющихся ключей")
    # Проверяем ссылочную целостность таблиц
    foreign_keys = [
        ("sentiment", "gmap_id", "venues", "gmap_id", False),
        ("sentiment", "group_code", "groups", "group_code", False),
        ("attributes", "group_code", "groups", "group_code", True),
        ("reviews", "gmap_id", "venues", "gmap_id", False),
        ("review_attributes", "review_id", "reviews", "review_id", False),
        ("review_attributes", "attribute_id", "attributes", "attribute_id", False),
        ("review_groups", "review_id", "reviews", "review_id", False),
        ("review_groups", "group_code", "groups", "group_code", False)
    ]
    for child, fk, parent, pk, allow_null in foreign_keys:
        condition = f"c.{fk} IS NOT NULL AND " if allow_null else ""
        invalid = fetch(con, f"""
            SELECT COUNT(*)
            FROM {child} c
            WHERE {condition} NOT EXISTS (
                SELECT 1
                FROM {parent} p
                WHERE p.{pk} = c.{fk}
            )
        """)[0][0]
        if invalid:
            raise ValueError(
                f"Нарушение ссылочной целостности: "
                f"{child}.{fk} -> {parent}.{pk}. "
                f"Некорректных записей: {invalid}"
            )
    # Проверяем допустимые значения числовых показателей
    value_checks = [
        ("venues", "avg_rating NOT BETWEEN 1 AND 5"),
        ("venues", "num_of_reviews < 0"),
        ("venues", "price_level NOT BETWEEN 1 AND 4"),
        ("venues", "cluster_id NOT BETWEEN 1 AND 5"),
        ("reviews", "rating NOT BETWEEN 1 AND 5"),
        ("sentiment", "mentions < 0"),
        ("sentiment", "n_pos < 0"),
        ("sentiment", "n_neg < 0"),
        ("sentiment", "n_pos + n_neg > mentions"),
        ("sentiment", "balance_eb NOT BETWEEN -1 AND 1"),
        ("sentiment", "share_pos_eb NOT BETWEEN 0 AND 1"),
        ("sentiment", "share_neg_eb NOT BETWEEN 0 AND 1"),
        ("attributes", "f1 NOT BETWEEN 0 AND 1")
    ]
    for table, condition in value_checks:
        invalid = fetch(con, f"""
            SELECT COUNT(*)
            FROM {table}
            WHERE {condition}
        """)[0][0]
        if invalid:
            raise ValueError(
                f"Таблица {table}: обнаружено "
                f"{invalid} некорректных записей. "
                f"Условие: {condition}"
            )
    # Проверяем количество заведений с тональностью D6
    expected_sentiment_venues = 50 if IS_DEMO else 21083
    actual_sentiment_venues = fetch(con, """
        SELECT COUNT(DISTINCT gmap_id)
        FROM sentiment
    """)[0][0]
    if actual_sentiment_venues != expected_sentiment_venues:
        raise ValueError(
            f"Заведений с тональностью: "
            f"ожидалось {expected_sentiment_venues}, "
            f"получено {actual_sentiment_venues}"
        )
    # Проверяем наличие названий характеристик
    missing_names = fetch(con, """
        SELECT COUNT(*)
        FROM attributes
        WHERE attribute_name IS NULL
           OR TRIM(attribute_name) = ''
    """)[0][0]
    if missing_names:
        raise ValueError(f"Характеристик без названия: {missing_names}")
    # Проверяем глобальные процентили D6
    validate_percentiles(con)
    # Проверяем сглаженные рейтинги B2
    validate_adjusted_ratings(con)
    print("   Все проверки целостности базы успешно пройдены")
# Контроль результатов формирования базы print_summary()
def print_summary(con):
    print("\nГотово. Таблицы базы", DB_PATH)
    # Подсчет количества строк в таблицах
    for table in ["venues", "sentiment", "groups", "attributes", "reviews", "review_attributes", "review_groups"]:
        n = fetch(con, f"SELECT count(*) FROM {table}")[0][0] # 
        print(f"   {table:<18} {n:>12,} строк") # Форматирование вывода
    print("\nКонтрольные цифры (сверьте с ноутбуками):")
    print("   Неконфликтных DOHMH High/Medium (ожидается 11228):",
          fetch(con, "SELECT count(*) FROM venues WHERE dohmh_reliable")[0][0]) # Проверка административного сопоставления DOHMH
    print("   Заведений с тональностью D6 (ожидается 21083):",
          fetch(con, "SELECT count(DISTINCT gmap_id) FROM sentiment")[0][0]) # Проверка количества заведений с тональностью D6
    print("   Характеристик без группы (ожидается 1, Экологичность вне 15 групп):",
          fetch(con, "SELECT count(*) FROM attributes WHERE group_code IS NULL")[0][0]) # Проверка характеристик без тематической группы
    print(con.execute("""SELECT attribute_id, attribute_name, group_name
                         FROM attributes
                         WHERE group_code IS NULL""").df().to_string(index=False))
    print("\nЦеновые категории:")
    print(con.execute("SELECT price, price_level, count(*) AS n FROM venues GROUP BY ALL ORDER BY 2").df()
          .to_string(index=False))
    print("\nНадежность групп (баланс тональности):")
    print(con.execute("SELECT group_code, group_name, round(reliability, 2) AS reliability, reliable "
                      "FROM groups").df().to_string(index=False))
    print("\nСглаженные рейтинги B2:")

    print(con.execute("""
        SELECT
            primary_type,
            COUNT(*) AS venues_total,
            COUNT(rating_adjusted) AS ratings_calculated,
            ROUND(AVG(rating_prior_mean), 4) AS prior_mean,
            ROUND(AVG(rating_adjusted), 4) AS adjusted_mean,
            ROUND(MIN(rating_adjusted), 4) AS adjusted_min,
            ROUND(MAX(rating_adjusted), 4) AS adjusted_max,
            COUNT(*) FILTER (
                WHERE low_review_count
            ) AS low_review_venues
        FROM venues
        GROUP BY primary_type
        ORDER BY primary_type
    """).df().to_string(index=False))
# Функция main() управляет последовательностью выполнения всех ранее определенных функций
def main():
    check_files()
    DB_PATH.parent.mkdir(exist_ok=True)
    # Создаем временную базу, не затрагивая существующую
    temp_db = DB_PATH.with_name(DB_PATH.stem + "_build.duckdb")
    if temp_db.exists():
        temp_db.unlink()
    con = duckdb.connect(str(temp_db))
    try:
        print("1/5 Заведения...")
        build_venues(con)
        print("2/5 Сглаженные рейтинги B2...")
        build_adjusted_ratings(con)
        print("3/5 Тональность D6...")
        build_sentiment(con)
        print("4/5 Словарь характеристик...")
        build_attributes(con)
        print("5/5 Отзывы...")
        build_reviews(con)
        validate_database(con)
        print_summary(con)
    finally:
        con.close()
    # Заменяем основную базу только после успешной сборки
    temp_db.replace(DB_PATH)
   
if __name__ == "__main__":
    main()
