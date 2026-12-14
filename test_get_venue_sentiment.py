"""Regression tests for get_venue_sentiment; no working database writes."""

import unittest
from unittest.mock import patch
import duckdb
from src.tools import get_venue_sentiment as s
from src.ranking_config import GROUP_CODES, MIN_GROUP_MENTIONS
CODES = list(GROUP_CODES)

class VenueSentimentTests(unittest.TestCase):
    def setUp(self):
        self.con = duckdb.connect(':memory:')
        self.addCleanup(self.con.close)
        self.con.execute("""
            CREATE TABLE venues (gmap_id VARCHAR)
        """)
        self.con.execute("""
            CREATE TABLE groups (group_code VARCHAR, group_name VARCHAR, reliability DOUBLE, reliable BOOLEAN)
        """)
        self.con.execute("""
            CREATE TABLE sentiment (gmap_id VARCHAR, group_code VARCHAR, group_name VARCHAR, mentions BIGINT, balance_eb DOUBLE,
                share_pos_eb DOUBLE, share_neg_eb DOUBLE, percentile_global DOUBLE, reference_size BIGINT)
        """)
        self.con.executemany('INSERT INTO venues VALUES (?)', [('full',), ('partial',), ('empty',)])
        self.con.executemany('INSERT INTO groups VALUES (?, ?, ?, ?)',
            [(c, c, .82 if i % 2 else .58, bool(i % 2)) for i, c in enumerate(CODES)])
        self.con.executemany('INSERT INTO sentiment VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
            [('full', c, c, 10, .4, .6, .2, 1.0, 2 if c == 'G02' else 1) for c in CODES]
            + [('partial', 'G02', 'G02', 5, 0., .3, .3, .5, 2)])
        def query(sql, params=None):
            cur = self.con.execute(sql, params or [])
            names = [d[0] for d in cur.description]
            return [dict(zip(names, row)) for row in cur.fetchall()]
        p = patch('src.tools.query', side_effect=query)
        self.query = p.start()
        self.addCleanup(p.stop)
    def test_structure(self):
        r = s('full')
        self.assertEqual(set(r), {'gmap_id', 'requested_groups', 'missing_groups', 'groups'})
        self.assertEqual(r['gmap_id'], 'full')
        self.assertEqual(r['requested_groups'], CODES)
        self.assertEqual(r['missing_groups'], [])
        self.assertEqual([g['group_code'] for g in r['groups']], CODES)
        for g in r['groups']:
            self.assertEqual(set(g), {'group_code',
                    'group_name',
                    'mentions',
                    'balance_eb',
                    'share_pos_eb',
                    'share_neg_eb',
                    'reliability',
                    'reliable',
                    'percentile_global',
                    'reference_size',
                    'has_data'})
    def test_filter(self):
        r = s('full', ['G14', 'G02'])
        self.assertEqual([g['group_code'] for g in r['groups']], ['G02', 'G14'])
        self.assertEqual(r['missing_groups'], [])
    def test_normalization(self):
        self.assertEqual(s(' full ', [' g02 ', 'G08', 'G02']), s('full', ['G02', 'G08']))
        self.assertEqual(s('full', None), s('full'))
        self.assertIn('error', s('FULL'))
    def test_invalid_groups(self):
        values = [[], 'G02', ('G02',), 123, ['G00'], ['G16'], ['G99'], ['G2'], [''], ['   '], ['G02', 'G99'],
            [123], [None], [True], ['G02', 123]]
        for value in values:
            with self.subTest(value=value):
                self.query.reset_mock()
                self.assertIn('error', s('full', value))
                self.query.assert_not_called()
    def test_invalid_ids(self):
        values = [123, None, True, ['full'], '', '   ', 'a' * 201]
        for value in values:
            with self.subTest(value=value):
                self.query.reset_mock()
                self.assertIn('error', s(value))
                self.query.assert_not_called()
        self.assertEqual(s('a' * 200)['error'], 'Заведение не найдено в базе')
    def test_missing_venue(self):
        self.assertEqual(s('unknown')['error'], 'Заведение не найдено в базе')
    def test_no_d6(self):
        self.assertEqual(s('empty'), {'gmap_id': 'empty', 'requested_groups': CODES, 'missing_groups': CODES, 'groups': []})
    def test_values_and_reliability(self):
        for g in s('full')['groups']:
            self.assertEqual(g['mentions'], 10)
            self.assertEqual(g['balance_eb'], .4)
            self.assertEqual(g['share_pos_eb'], .6)
            self.assertEqual(g['share_neg_eb'], .2)
            self.assertAlmostEqual(g['balance_eb'], g['share_pos_eb'] - g['share_neg_eb'])
            self.assertEqual(g['reliable'], g['reliability'] >= .70)
            self.assertEqual(g['percentile_global'], 1.0)
            self.assertEqual(g['reference_size'], 2 if g['group_code'] == 'G02' else 1)
            self.assertIs(g['has_data'], True)
    def test_sql_parameterization(self):
        for value in ['%', '_', "'", "' OR 1=1 --"]:
            with self.subTest(value=value):
                self.assertIn('error', s(value))
                self.assertIn('error', s('full', [value]))
        self.assertEqual(len(s('full')['groups']), 15)
    def test_reproducibility(self):
        for args in [('full',), ('full', ['G02', 'G08']), ('empty',)]:
            expected = s(*args)
            for _ in range(10):
                self.assertEqual(s(*args), expected)
    def test_100_partial(self):
        r = s('partial')
        self.assertEqual([g['group_code'] for g in r['groups']], ['G02'])
        self.assertEqual(r['missing_groups'], [c for c in CODES if c != 'G02'])
    def test_101_selected_missing(self):
        r = s('partial', ['G01', 'G03'])
        self.assertEqual(r['groups'], [])
        self.assertEqual(r['missing_groups'], ['G01', 'G03'])
        self.assertNotIn('error', r)
    def test_102_duplicate_venue(self):
        self.con.execute("INSERT INTO venues VALUES ('full')")
        self.assertEqual(s('full')['error'], 'Нарушение уникальности идентификатора заведения')
    def test_103_duplicate_sentiment(self):
        self.con.execute("""
            INSERT INTO sentiment
            SELECT *
            FROM sentiment
            WHERE gmap_id = 'full' AND group_code = 'G02'
        """)
        self.assertEqual(s('full')['error'], 'Нарушение уникальности оценок тематических групп D6')
    def test_104_duplicate_group(self):
        self.con.execute("""
            INSERT INTO groups
            SELECT *
            FROM groups
            WHERE group_code = 'G02'
        """)
        self.assertEqual(s('full')['error'], 'Нарушение уникальности оценок тематических групп D6')
    def test_105_empty_venues(self):
        self.con.execute('DELETE FROM venues')
        self.assertEqual(s('full')['error'], 'Заведение не найдено в базе')
    def test_106_empty_sentiment(self):
        self.con.execute('DELETE FROM sentiment')
        r = s('full')
        self.assertEqual(r['groups'], [])
        self.assertEqual(r['missing_groups'], CODES)
    def test_107_precision(self):
        self.con.execute("""
            UPDATE sentiment
            SET balance_eb = .123456789,
                share_pos_eb = .423456789,
                share_neg_eb = .3,
                percentile_global = .987654321
            WHERE gmap_id = 'full' AND group_code = 'G02'
        """)
        g = s('full', ['G02'])['groups'][0]
        self.assertEqual(g['balance_eb'], .123456789)
        self.assertEqual(g['share_pos_eb'], .423456789)
        self.assertEqual(g['share_neg_eb'], .3)
        self.assertEqual(g['percentile_global'], .987654321)
    def test_108_zero_vs_missing(self):
        r = s('partial', ['G02', 'G03'])
        self.assertEqual(r['groups'][0]['balance_eb'], 0.)
        self.assertEqual(r['missing_groups'], ['G03'])
    def test_109_unreliable(self):
        g = s('full', ['G01'])['groups'][0]
        self.assertIs(g['reliable'], False)
        self.assertEqual(g['reliability'], .58)
        self.assertIs(g['has_data'], True)
    def test_110_missing_reference(self):
        # INNER JOIN hides an orphan.
        # Database preparation must reject such records.
        self.con.execute("""
            DELETE FROM groups
            WHERE group_code = 'G02'
        """)
        r = s('full', ['G02', 'G03'])
        self.assertEqual(r['missing_groups'], ['G02'])
        self.assertEqual([g['group_code'] for g in r['groups']], ['G03'])
    def test_111_insufficient_mentions(self):
        self.con.execute("""
            UPDATE sentiment
            SET mentions = ?,
                percentile_global = NULL,
                reference_size = 1
            WHERE gmap_id = 'full' AND group_code = 'G02'
        """, [MIN_GROUP_MENTIONS - 1])
        r = s('full', ['G02'])
        g = r['groups'][0]
        self.assertIs(g['has_data'], False)
        self.assertIsNone(g['percentile_global'])
        self.assertEqual(g['reference_size'], 1)
        self.assertEqual(r['missing_groups'], [])
    def test_112_exact_threshold(self):
        g = s('partial', ['G02'])['groups'][0]
        self.assertEqual(g['mentions'], MIN_GROUP_MENTIONS)
        self.assertEqual(g['percentile_global'], .5)
        self.assertIs(g['has_data'], True)
    def test_113_missing_percentile(self):
        self.con.execute("""
            UPDATE sentiment
            SET percentile_global = NULL
            WHERE gmap_id = 'full' AND group_code = 'G02'
        """)
        g = s('full', ['G02'])['groups'][0]
        self.assertGreaterEqual(g['mentions'], MIN_GROUP_MENTIONS)
        self.assertIsNone(g['percentile_global'])
        self.assertIs(g['has_data'], False)
    def test_114_zero_reference_size(self):
        self.con.execute("""
            UPDATE sentiment
            SET mentions = 0,
                percentile_global = NULL,
                reference_size = 0
            WHERE group_code = 'G02'
        """)
        g = s('full', ['G02'])['groups'][0]
        self.assertEqual(g['mentions'], 0)
        self.assertEqual(g['reference_size'], 0)
        self.assertIsNone(g['percentile_global'])
        self.assertIs(g['has_data'], False)
    def test_115_boolean_has_data(self):
        self.con.execute("""
            UPDATE sentiment
            SET mentions = 0,
                percentile_global = NULL,
                reference_size = 0
            WHERE gmap_id = 'full' AND group_code = 'G04'
        """)
        rows = s('full')['groups']
        for g in rows:
            self.assertIsInstance(g['has_data'], bool)
            self.assertEqual(g['has_data'], (g['mentions'] >= MIN_GROUP_MENTIONS and g['percentile_global'] is not None))
if __name__ == '__main__':
    unittest.main(verbosity=2)