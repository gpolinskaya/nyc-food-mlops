"""
Проверка инструментов на настоящей базе без LLM и без API-ключа.

Запуск:
    python scripts/check_tools.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.database import DB_PATH
from src.tools import (get_review_evidence, get_venue_profile, get_venue_sentiment,
                       rank_venues, resolve_preferences, search_venues)


def show(title, data):
    print("\n=== " + title)
    print(json.dumps(data, ensure_ascii=False, indent=1, default=str)[:1500])


print("База:", DB_PATH)
prefs = resolve_preferences(["шум", "персонал", "атмосфер"])
show("resolve_preferences", prefs["matched_attributes"])

found = search_venues(borough="Manhattan", venue_types=["Restaurant"], max_price_level=2,
                      dohmh_reliable_only=True, limit=30)
print("\nНайдено ресторанов Манхэттена, цена не выше средней, DOHMH High/Medium:", found["total_found"])
ids = [v["gmap_id"] for v in found["venues"] if v["has_sentiment"]]

if ids:
    show("get_venue_profile", get_venue_profile(ids[0]))
    show("get_venue_sentiment", get_venue_sentiment(ids[0]))
    show("rank_venues (персонал x2, атмосфера x1)", rank_venues(ids, {"G08": 2, "G02": 1})["ranked"][:5])
    noise = [a["attribute_id"] for a in prefs["matched_attributes"] if a["keyword"] == "шум"]
    show("get_review_evidence (шум)", get_review_evidence(ids[0], noise[:1] or None, limit=3))
else:
    print("Нет кандидатов с тональностью D6 - проверьте сборку базы.")
