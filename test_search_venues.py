"""Regression tests for search_venues; run from project root.
Uses only an isolated DuckDB database in memory, without LLM or API calls.
"""
import unittest
from unittest.mock import patch

import duckdb
import src.tools as t


class SearchVenuesTests(unittest.TestCase):
    def setUp(self):
        self.con = duckdb.connect(':memory:')
        self.addCleanup(self.con.close)
        self.con.execute('''CREATE TABLE venues (
            gmap_id VARCHAR PRIMARY KEY, name VARCHAR, address VARCHAR,
            BoroName VARCHAR, primary_type VARCHAR, price VARCHAR,
            price_level BIGINT, avg_rating DOUBLE, num_of_reviews BIGINT,
            dohmh_match_status VARCHAR, dohmh_reliable BOOLEAN, cluster_name VARCHAR
        )''')
        self.con.execute('CREATE TABLE sentiment (gmap_id VARCHAR)')
        self.types = ['Restaurant', 'Quick Service', 'Bar & Pub', 'Coffee & Tea',
                      'Bakery & Desserts', 'Pizzeria', 'Cafe', 'Fast Casual',
                      'Street Food & Food Truck', 'Takeout', 'Canteen & Cafeteria',
                      'Catering & Institutional Foodservice']
        rows = [
            ('A', 'Quiet Cafe 100%', '1 Test St', 'Brooklyn', 'Cafe', 'Недорого', 1, 4.8, 100, 'High', True, None),
            ('B', 'Cafe_Club', '2 Test St', 'Brooklyn', 'Restaurant', 'Средняя цена', 2, 4.5, 100, 'Medium', True, 'K1'),
            ('C', 'Luxury', '3 Test St', 'Manhattan', 'Restaurant', 'Очень дорого', 4, 5.0, 80, 'Low', False, None),
            ('D', 'Unknown', '4 Test St', 'Queens', 'Pizzeria', None, None, None, None, None, False, None),
            ('E', 'Other', '5 Test St', 'Bronx', 'Bar & Pub', 'Дорого', 3, 3.5, 0, 'Low', False, None),
            ('F', "Joe's", '6 Test St', 'Staten Island', 'Coffee & Tea', 'Недорого', 1, 4.0, 10, 'High', True, None),
        ]
        # Reverse insertion order to exercise the secondary sorting key.
        self.con.executemany('INSERT INTO venues VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)', rows[::-1])
        self.con.execute("INSERT INTO sentiment VALUES ('A'), ('A'), ('C')")
        p = patch('src.tools.query', side_effect=self.query)
        p.start()
        self.addCleanup(p.stop)

    def query(self, sql, params=None):
        cur = self.con.execute(sql, params or [])
        cols = [c[0] for c in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]

    def ids(self, **kwargs):
        r = t.search_venues(**kwargs)
        self.assertNotIn('error', r)
        self.assertEqual(r['returned'], len(r['venues']))
        return [v['gmap_id'] for v in r['venues']]

    def test_baseline_and_structure(self):
        r = t.search_venues()
        self.assertEqual(set(r), {'total_found', 'returned', 'venues'})
        self.assertEqual(r['total_found'], 6)
        self.assertEqual(r['returned'], 6)
        self.assertEqual(self.ids(), ['A', 'B', 'C', 'F', 'E', 'D'])
        fields = {'gmap_id', 'name', 'address', 'borough', 'primary_type', 'price',
                  'avg_rating', 'num_of_reviews', 'dohmh_match_status', 'dohmh_reliable',
                  'cluster_name', 'has_sentiment'}
        for v in r['venues']:
            self.assertEqual(set(v), fields)
        self.assertEqual(len(set(self.ids())), 6)

    def test_boroughs(self):
        for alias in ['Brooklyn', 'Бруклин', ' BROOKLYN ']:
            with self.subTest(alias=alias):
                self.assertEqual(self.ids(borough=alias), ['A', 'B'])
        for alias in ['Bronx', 'The Bronx', 'Бронкс']:
            self.assertEqual(self.ids(borough=alias), ['E'])
        self.assertEqual(self.ids(borough='Manhattan'), ['C'])
        self.assertEqual(self.ids(borough='Queens'), ['D'])
        self.assertEqual(self.ids(borough='Staten Island'), ['F'])
        self.assertEqual(t.search_venues(borough=None), t.search_venues())
        for bad in ['', ' ', 'London']:
            self.assertIn('error', t.search_venues(borough=bad))

    def test_venue_types(self):
        for alias in ['Restaurant', 'Ресторан', ' RESTAURANT ']:
            self.assertEqual(self.ids(venue_types=[alias]), ['B', 'C'])
        self.assertEqual(self.ids(venue_types=['Restaurant', 'Ресторан', 'Cafe', 'Кафе']), ['A', 'B', 'C'])
        self.assertEqual(t.search_venues(venue_types=None), t.search_venues())
        for bad in [[], [''], [' '], ['Hotel'], ['Restaurant', 'Hotel']]:
            self.assertIn('error', t.search_venues(venue_types=bad))
        for alias, canonical in t.VENUE_TYPE_ALIASES.items():
            with self.subTest(alias=alias):
                self.assertEqual(self.ids(venue_types=[alias]), self.ids(venue_types=[canonical]))

    def test_price(self):
        for level, expected in [(1, ['A','F']), (2, ['A','B','F']), (3, ['A','B','F','E']), (4, ['A','B','C','F','E'])]:
            self.assertEqual(self.ids(max_price_level=level), expected)
        for bad in [0, -1, 5, 2.5, True, '2']:
            self.assertIn('error', t.search_venues(max_price_level=bad))
        self.assertEqual(t.search_venues(max_price_level=None), t.search_venues())

    def test_rating(self):
        for rating, expected in [(1,['A','B','C','F','E']), (4,['A','B','C','F']), (4.5,['A','B','C']), (5,['C'])]:
            self.assertEqual(self.ids(min_rating=rating), expected)
        for bad in [0,-1,5.1,6,float('nan'),float('inf'),True,'4.5']:
            self.assertIn('error', t.search_venues(min_rating=bad))
        self.assertEqual(t.search_venues(min_rating=None), t.search_venues())

    def test_dohmh(self):
        self.assertEqual(self.ids(dohmh_reliable_only=True), ['A','B','F'])
        self.assertEqual(t.search_venues(dohmh_reliable_only=False), t.search_venues())
        for bad in [1,0,'True',None]:
            self.assertIn('error', t.search_venues(dohmh_reliable_only=bad))

    def test_name(self):
        for name in ['Quiet Cafe 100%', ' QUIET CAFE 100% ', 'Quiet Cafe']:
            self.assertEqual(self.ids(name_contains=name), ['A'])
        self.assertEqual(self.ids(name_contains='cafe'), ['A','B'])
        self.assertEqual(self.ids(name_contains='xyz123abc'), [])
        self.assertEqual(self.ids(name_contains='a'*200), [])
        for bad in ['', ' ', 'a'*201]:
            self.assertIn('error', t.search_venues(name_contains=bad))
        self.assertEqual(t.search_venues(name_contains=None), t.search_venues())

    def test_sql_parameterization(self):
        payload = "' OR 1=1 --"
        self.assertEqual(self.ids(name_contains=payload), [])
        self.assertIn('error', t.search_venues(borough=payload))
        self.assertIn('error', t.search_venues(venue_types=[payload]))
        self.assertEqual(self.ids(name_contains="'"), ['F'])

    def test_combined_filters(self):
        self.assertEqual(self.ids(borough='Бруклин', venue_types=['Ресторан','Кафе'], max_price_level=2, min_rating=4.5), ['A','B'])
        self.assertEqual(self.ids(borough='Бруклин', venue_types=['Кафе'], max_price_level=1, min_rating=4.5, dohmh_reliable_only=True, name_contains='Quiet', limit=1), ['A'])
        self.assertEqual(self.ids(borough='Manhattan', name_contains='Quiet'), [])

    def test_limit_and_reproducibility(self):
        full = self.ids(limit=200)
        for n in [1,2,5,6,50,200]:
            r = t.search_venues(limit=n)
            self.assertEqual(r['total_found'], 6)
            self.assertEqual(self.ids(limit=n), full[:n])
        for bad in [0,-1,201,500,2.5,True,'10']:
            self.assertIn('error', t.search_venues(limit=bad))
        r = t.search_venues(borough='Brooklyn')
        for _ in range(10):
            self.assertEqual(t.search_venues(borough='Brooklyn'), r)

    def test_sentiment(self):
        r = t.search_venues()
        self.assertEqual({v['gmap_id']: v['has_sentiment'] for v in r['venues']},
                         {k: k in {'A','C'} for k in 'ABCDEF'})
        self.assertTrue(all(type(v['has_sentiment']) is bool for v in r['venues']))

    def test_116_more_than_200(self):
        self.con.execute('''INSERT INTO venues
            SELECT 'X' || lpad(i::VARCHAR, 3, '0'), 'Extra', 'Test', 'Brooklyn',
            'Restaurant', 'Недорого', 1, 4.0, 200, 'High', TRUE, NULL
            FROM range(205) AS r(i)''')
        r = t.search_venues(limit=200)
        self.assertEqual(r['total_found'], 211)
        self.assertEqual(r['returned'], 200)
        self.assertEqual([v['gmap_id'] for v in r['venues']], [f'X{i:03d}' for i in range(200)])

    def test_117_null_reviews_last(self):
        self.assertEqual(self.ids(), ['A','B','C','F','E','D'])
        self.assertIsNone(t.search_venues()['venues'][-1]['num_of_reviews'])

    def test_118_price_level_four(self):
        self.assertNotIn('C', self.ids(max_price_level=3))
        self.assertIn('C', self.ids(max_price_level=4))

    def test_119_null_rating_without_filter(self):
        self.assertIn('D', self.ids())

    def test_120_null_rating_with_filter(self):
        self.assertNotIn('D', self.ids(min_rating=1))

    def test_121_all_twelve_types(self):
        self.con.execute('DELETE FROM venues')
        self.con.execute('DELETE FROM sentiment')
        self.con.executemany('INSERT INTO venues (gmap_id, primary_type) VALUES (?, ?)',
                             [(f'T{i:02d}', typ) for i, typ in enumerate(self.types)])
        self.assertEqual(set(t.VENUE_TYPES), set(self.types))
        for i, typ in enumerate(self.types):
            with self.subTest(typ=typ):
                self.assertEqual(self.ids(venue_types=[typ]), [f'T{i:02d}'])

    def test_122_literal_symbols(self):
        self.assertEqual(self.ids(name_contains='%'), ['A'])
        self.assertEqual(self.ids(name_contains='_'), ['B'])

    def test_123_empty_venues(self):
        self.con.execute('DELETE FROM venues')
        self.assertEqual(t.search_venues(), {'total_found':0, 'returned':0, 'venues':[]})

    def test_124_empty_sentiment(self):
        self.con.execute('DELETE FROM sentiment')
        rows = t.search_venues()['venues']
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(v['has_sentiment'] is False for v in rows))


if __name__ == '__main__':
    unittest.main(verbosity=2)
