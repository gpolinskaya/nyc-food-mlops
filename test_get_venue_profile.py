"""Regression tests for get_venue_profile. Run from project root:
    python test_get_venue_profile.py
Uses only an in-memory DuckDB database; no LLM or working database writes.
"""
import unittest
from unittest.mock import patch

import duckdb
from src.tools import get_venue_profile


FIELDS = {
    'gmap_id', 'name', 'address', 'latitude', 'longitude', 'borough',
    'primary_type', 'cuisine', 'price', 'price_level', 'avg_rating',
    'num_of_reviews', 'url', 'dohmh_match_status', 'dohmh_reliable',
    'camis', 'last_inspection_date', 'cluster_id', 'cluster_name',
    'has_sentiment',
}


class ProfileTests(unittest.TestCase):
    def setUp(self):
        self.con = duckdb.connect(':memory:')
        self.addCleanup(self.con.close)
        self.con.execute('''CREATE TABLE venues (
            gmap_id VARCHAR, name VARCHAR, address VARCHAR,
            latitude DOUBLE, longitude DOUBLE, BoroName VARCHAR,
            primary_type VARCHAR, cuisine VARCHAR, price VARCHAR,
            price_level INTEGER, avg_rating DOUBLE, num_of_reviews INTEGER,
            url VARCHAR, dohmh_match_status VARCHAR, dohmh_reliable BOOLEAN,
            camis VARCHAR, last_inspection_date DATE, cluster_id INTEGER,
            cluster_name VARCHAR
        )''')
        self.con.execute('CREATE TABLE sentiment (gmap_id VARCHAR, group_code VARCHAR)')
        self.con.execute('''INSERT INTO venues VALUES
            ('0xAb', 'Test Restaurant', 'Test address', 40.7, -73.9,
             'Brooklyn', 'Restaurant', 'Italian', 'Medium', 2, 4.5, 100,
             'https://example.com', 'High', TRUE, '123', DATE '2021-05-01',
             1, 'Test cluster'),
            ('0xCd', 'Test Cafe', NULL, NULL, NULL, 'Queens', 'Cafe',
             NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL)''')
        self.con.execute("INSERT INTO sentiment VALUES ('0xAb', 'G02')")
        patcher = patch('src.tools.query', side_effect=self._query_impl)
        self.mock_query = patcher.start()
        self.addCleanup(patcher.stop)

    def _query_impl(self, sql, params=None):
        # Helper is invoked by the patched query; not a unittest test.
        cursor = self.con.execute(sql, params or [])
        columns = [c[0] for c in cursor.description]
        return [dict(zip(columns, row)) for row in cursor.fetchall()]

    def test_01_known_profile(self):
        r = get_venue_profile('0xAb')
        self.assertEqual(r['gmap_id'], '0xAb')
        self.assertEqual(r['name'], 'Test Restaurant')
        self.assertEqual(r['borough'], 'Brooklyn')
        self.assertEqual(r['avg_rating'], 4.5)
        self.assertEqual(r['num_of_reviews'], 100)
        self.assertEqual(r['price_level'], 2)
        self.assertIs(r['dohmh_reliable'], True)

    def test_02_output_contract(self):
        r = get_venue_profile('0xAb')
        self.assertEqual(set(r), FIELDS)
        self.assertNotIn('BoroName', r)
        self.assertIsInstance(r['has_sentiment'], bool)

    def test_03_strip(self):
        self.assertEqual(get_venue_profile('  0xAb  '), get_venue_profile('0xAb'))

    def test_04_identifier_exact(self):
        for value in ('0xab', '0XAb', '0x Ab'):
            with self.subTest(value=value):
                self.assertIn('error', get_venue_profile(value))

    def test_05_invalid_types(self):
        for value in (123, None, True, ['0xAb'], 1.5):
            with self.subTest(value=value):
                self.assertEqual(get_venue_profile(value),
                                 {'error': 'Идентификатор заведения должен быть строкой'})
        self.mock_query.assert_not_called()

    def test_06_empty(self):
        for value in ('', '   ', '\t\n'):
            with self.subTest(value=value):
                self.assertEqual(get_venue_profile(value),
                                 {'error': 'Идентификатор заведения не должен быть пустым'})
        self.mock_query.assert_not_called()

    def test_07_length_boundary(self):
        key = 'a' * 200
        self.con.execute("INSERT INTO venues (gmap_id, name) VALUES (?, 'Boundary')", [key])
        self.assertEqual(get_venue_profile(key)['gmap_id'], key)
        self.mock_query.reset_mock()
        self.assertEqual(get_venue_profile('a' * 201),
                         {'error': 'Слишком длинный идентификатор заведения'})
        self.mock_query.assert_not_called()

    def test_08_not_found(self):
        self.assertEqual(get_venue_profile('missing'),
                         {'error': 'Заведение missing не найдено в базе'})

    def test_09_parameterization(self):
        for value in ('%', '_', "'", "' OR 1=1 --"):
            with self.subTest(value=value):
                self.assertIn('error', get_venue_profile(value))
        # A literal identifier containing SQL-like text must still work.
        key = "' OR 1=1 --"
        self.con.execute("INSERT INTO venues (gmap_id, name) VALUES (?, 'Literal')", [key])
        self.assertEqual(get_venue_profile(key)['name'], 'Literal')

    def test_10_sentiment_flag(self):
        self.assertIs(get_venue_profile('0xAb')['has_sentiment'], True)
        self.assertIs(get_venue_profile('0xCd')['has_sentiment'], False)

    def test_11_repeatability(self):
        expected = get_venue_profile('0xAb')
        for _ in range(10):
            self.assertEqual(get_venue_profile('0xAb'), expected)

    def test_34_duplicate_two(self):
        self.con.execute("INSERT INTO venues SELECT * FROM venues WHERE gmap_id = '0xAb'")
        self.assertEqual(get_venue_profile('0xAb'), {
            'error': 'Нарушение уникальности идентификатора заведения', 'gmap_id': '0xAb'})

    def test_35_duplicate_more_than_two(self):
        self.con.execute("INSERT INTO venues SELECT * FROM venues WHERE gmap_id = '0xAb'")
        self.con.execute("INSERT INTO venues SELECT * FROM venues WHERE gmap_id = '0xAb'")
        self.assertEqual(get_venue_profile('0xAb'), {
            'error': 'Нарушение уникальности идентификатора заведения', 'gmap_id': '0xAb'})

    def test_36_empty_venues(self):
        self.con.execute('DELETE FROM venues')
        self.assertEqual(get_venue_profile('0xAb'),
                         {'error': 'Заведение 0xAb не найдено в базе'})

    def test_37_empty_sentiment(self):
        self.con.execute('DELETE FROM sentiment')
        self.assertIs(get_venue_profile('0xAb')['has_sentiment'], False)

    def test_38_null_sentiment_identifier(self):
        self.con.execute("INSERT INTO sentiment VALUES (NULL, 'G04')")
        self.assertIs(get_venue_profile('0xCd')['has_sentiment'], False)
        self.assertIs(get_venue_profile('0xAb')['has_sentiment'], True)

    def test_39_multiple_sentiment_rows(self):
        self.con.execute("INSERT INTO sentiment VALUES ('0xAb', 'G04'), ('0xAb', 'G06')")
        r = get_venue_profile('0xAb')
        self.assertEqual(set(r), FIELDS)
        self.assertIs(r['has_sentiment'], True)

    def test_40_extra_column(self):
        expected = get_venue_profile('0xAb')
        self.con.execute('ALTER TABLE venues ADD COLUMN internal_note VARCHAR')
        self.con.execute("UPDATE venues SET internal_note = 'internal data'")
        self.assertEqual(get_venue_profile('0xAb'), expected)

    def test_41_optional_nulls(self):
        r = get_venue_profile('0xCd')
        self.assertEqual(set(r), FIELDS)
        for field in FIELDS - {'gmap_id', 'name', 'borough', 'primary_type', 'has_sentiment'}:
            with self.subTest(field=field):
                self.assertIsNone(r[field])
        self.assertIs(r['has_sentiment'], False)


if __name__ == '__main__':
    unittest.main(verbosity=2)
