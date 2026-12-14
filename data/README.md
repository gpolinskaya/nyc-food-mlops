# Данные

База data/nyc_food.duckdb собирается скриптом scripts/prepare_data.py из готовых результатов
исследования. Исходные данные и сама база в репозиторий не выкладываются.


## Исходные файлы (в папке исследования, например C:/GP_Projects)

    nyc_food_classified_v2.parquet       карточки Google: название, адрес, рейтинг, цена, район (D3)
    D4_NYC_integrated_30628.csv          тип V4 и сопоставление с DOHMH (D4)
    D6_venue_sentiment.parquet           сглаженная тональность: заведение x 15 групп и сегмент К1-К5 (D5, D6)
    D6_sentiment_reliability.parquet     надежность групп (D6)
    D6_mention_sentiment.parquet         тональность: отзыв x группа (D6)
    5_attribute_dictionary_v6.xlsx       названия и определения 136 характеристик, лист "Словарь v3" (D2)
    reviews_processed/ml_data/attribute_reliability.parquet       группы и качество классификатора (D2)
    reviews_processed/ml_data/svm_full_corpus/reviews/*.parquet   тексты отзывов (D2)
    reviews_processed/ml_data/svm_full_corpus/labels/*.parquet    отзыв x характеристика (D2)

Если папка svm_full_corpus лежит в другом месте, укажите ее в .env: D5_SVM_DIR=путь


## Таблицы базы

    venues              одна строка = одно заведение (30628): карточка, тип V4, DOHMH, сегмент D5
    sentiment           заведение x группа: число упоминаний и сглаженный баланс тональности D6
    groups              15 групп, надежность баланса, признак reliable (от 0,70)
    attributes          136 характеристик: название RU и EN, определение, группа, надежность
    reviews             тексты отзывов
    review_attributes   какие характеристики найдены в отзыве (D2)
    review_groups       тональность группы в отзыве (D6)

Основные поля venues: gmap_id, name, address, BoroName, primary_type, price, price_level (1 Недорого, 2 Средняя цена, 3 Дорого, 4 Очень дорого),
avg_rating, num_of_reviews, dohmh_match_status, dohmh_reliable (неконфликтное High/Medium),
camis, last_inspection_date, cluster_name.

Сегменты К1-К5 берутся из столбца cluster файла D6_venue_sentiment.parquet: они совпадают
с D5_clusters.parquet для всех 21083 заведений, поэтому отдельный файл D5 не нужен.

## База демонстрационных броней data/bookings.duckdb

Создается автоматически при первой брони, в репозиторий не выкладывается.

    bookings        одна строка = одна бронь: booking_id (DEMO-xxxxx), gmap_id, дата, время,
                    число гостей, имя, status (confirmed или cancelled), demo = TRUE
    booking_events  история операций: время, событие, номер брони, параметры
