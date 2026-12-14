import duckdb
from unittest.mock import patch
from src.tools import resolve_preferences

con = duckdb.connect(":memory:")

try:
    con.execute("""
        CREATE TABLE groups (
            group_code VARCHAR, group_name VARCHAR,
            reliability DOUBLE, reliable BOOLEAN
        )
    """)
    con.execute("INSERT INTO groups VALUES ('G02', 'Атмосфера', 0.75, TRUE)")
    con.execute("""
        CREATE TABLE attributes (
            attribute_id VARCHAR, attribute_name VARCHAR,
            attribute_name_en VARCHAR, definition VARCHAR,
            group_code VARCHAR, group_name VARCHAR,
            f1 DOUBLE, reliable_attribute BOOLEAN
        )
    """)
    con.execute("""
        INSERT INTO attributes VALUES (
            'A001', 'Уровень шума', 'Noise level',
            'Громкость музыки и окружающих звуков',
            'G02', 'Атмосфера', 0.85, TRUE
        )
    """)
    con.executemany("INSERT INTO attributes VALUES (?, ?, ?, ?, ?, ?, ?, ?)", [
        (f"T{i:03d}", f"Тестовая характеристика {i}",
         f"Test attribute {i}", "Тестовое определение", "G02",
         "Атмосфера", 0.80, True)
        for i in range(1, 16)
    ])

    def fake_query(sql, params=None):
        cursor = con.execute(sql, params or [])
        columns = [col[0] for col in cursor.description]
        return [dict(zip(columns, row)) for row in cursor.fetchall()]

    with patch("src.tools.query", side_effect=fake_query):
        # Test 27: English name
        r = resolve_preferences(["noise"])
        assert len(r["matched_attributes"]) == 1
        assert r["matched_attributes"][0]["attribute_id"] == "A001"
        assert r["matched_attributes"][0]["match_priority"] == 2
        print("Test 27: PASSED")

        # Test 18: Definition-only match
        r = resolve_preferences(["громкость"])
        assert len(r["matched_attributes"]) == 1
        assert r["matched_attributes"][0]["attribute_id"] == "A001"
        assert r["matched_attributes"][0]["match_priority"] == 3
        print("Test 18: PASSED")

        # Test 28: Result limit and stable ordering
        r = resolve_preferences(["тестовая"])
        assert len(r["matched_attributes"]) == 10
        expected_ids = [f"T{i:03d}" for i in range(1, 11)]
        actual_ids = [a["attribute_id"] for a in r["matched_attributes"]]
        assert actual_ids == expected_ids
        print("Test 28: PASSED")
finally:
    con.close()

print("All isolated tests passed")
