"""Isolated tests of the actual prepare_data functions; no working DB writes.
Run from project root: python -m unittest -v test_build_percentiles
"""
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
from scripts import prepare_data as prep
from src.ranking_config import GROUP_CODES, MIN_GROUP_MENTIONS


class BuildPercentilesTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.con = duckdb.connect(':memory:')
        self.addCleanup(self.con.close)
        self.venue_file = self.root / 'sentiment.parquet'
        self.reliability_file = self.root / 'reliability.parquet'
        pq.write_table(pa.table({
            'group_code': list(GROUP_CODES),
            'measure': ['balance'] * len(GROUP_CODES),
            'reliability': [0.8] * len(GROUP_CODES),
        }), self.reliability_file)
        p = patch.dict(prep.FILES, {'d6_venue': self.venue_file,
                                    'd6_reliability': self.reliability_file})
        p.start()
        self.addCleanup(p.stop)
        self.n = MIN_GROUP_MENTIONS

    def build(self, rows):
        # rows: (gmap_id, group_code, mentions, balance_eb)
        # Explicit Arrow types preserve NaN as distinct from NULL.
        pq.write_table(pa.table({
            'gmap_id': pa.array([r[0] for r in rows], type=pa.string()),
            'group_code': pa.array([r[1] for r in rows], type=pa.string()),
            'group_name': pa.array([r[1] for r in rows], type=pa.string()),
            'n': pa.array([r[2] for r in rows], type=pa.int64()),
            'n_pos': pa.array([0] * len(rows), type=pa.int64()),
            'n_neg': pa.array([0] * len(rows), type=pa.int64()),
            'balance_eb': pa.array([r[3] for r in rows], type=pa.float64()),
            'share_pos_eb': pa.array([0.0] * len(rows), type=pa.float64()),
            'share_neg_eb': pa.array([0.0] * len(rows), type=pa.float64()),
        }), self.venue_file)
        prep.build_sentiment(self.con)

    def results(self):
        return self.con.execute('''SELECT gmap_id, group_code, percentile_global,
                                    reference_size FROM sentiment
                                    ORDER BY gmap_id, group_code''').fetchall()

    def test_47_no_eligible(self):
        self.build([('a','G01',0,0.1), ('b','G01',self.n-1,0.9)])
        self.assertEqual(self.results(), [('a','G01',None,0), ('b','G01',None,0)])
        prep.validate_percentiles(self.con)

    def test_48_one_eligible(self):
        self.build([('a','G01',self.n,0.1), ('b','G01',self.n-1,0.9)])
        self.assertEqual(self.results(), [('a','G01',1.0,1), ('b','G01',None,1)])
        prep.validate_percentiles(self.con)

    def test_49_all_tied(self):
        self.build([(c,'G01',self.n,0.25) for c in 'abcd'])
        self.assertEqual(self.results(), [(c,'G01',0.625,4) for c in 'abcd'])
        prep.validate_percentiles(self.con)

    def test_50_nonfinite_balance(self):
        for value in [math.nan, math.inf, -math.inf]:
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, 'Некорректных записей D6'):
                    self.build([('a','G01',self.n,value)])

    def test_51_negative_mentions(self):
        with self.assertRaisesRegex(ValueError, 'Некорректных записей D6'):
            self.build([('a','G01',-1,0.0)])

    def test_52_null_balance(self):
        with self.assertRaisesRegex(ValueError, 'Некорректных записей D6'):
            self.build([('a','G01',self.n,None)])

    def test_53_duplicate_composite_key(self):
        # Keep the expected demo row counts unchanged, so the actual
        # validate_database composite-key check must detect the duplicate.
        rows = [(f'v{i:02d}',g,0,0.0) for i in range(50) for g in GROUP_CODES]
        rows[1] = rows[0]
        self.build(rows)
        self.con.execute('CREATE TABLE venues AS SELECT range AS gmap_id FROM range(60)')
        self.con.execute('CREATE TABLE attributes AS SELECT range AS attribute_id FROM range(5)')
        self.con.execute('CREATE TABLE reviews AS SELECT range AS review_id FROM range(600)')
        self.con.execute('CREATE TABLE review_attributes AS SELECT range AS review_id, 1 AS attribute_id FROM range(600)')
        self.con.execute("CREATE TABLE review_groups AS SELECT range AS review_id, 'G01' AS group_code FROM range(600)")
        with patch.object(prep, 'IS_DEMO', True):
            with self.assertRaisesRegex(ValueError, 'повторяющихся ключей'):
                prep.validate_database(self.con)

    def test_54_reproducibility(self):
        rows = [('a','G01',self.n,-0.5), ('b','G01',self.n,0.5),
                ('c','G01',self.n,0.5), ('d','G01',self.n-1,0.9),
                ('a','G02',self.n,0.9)]
        self.build(rows)
        first = self.results()
        self.build(list(reversed(rows)))
        self.assertEqual(self.results(), first)
        prep.validate_percentiles(self.con)

    def test_55_group_independence(self):
        self.build([('a','G01',self.n,0.1), ('b','G01',self.n,0.2),
                    ('a','G02',self.n,0.9), ('b','G02',self.n-1,-0.9)])
        self.assertEqual(self.results(), [('a','G01',0.5,2), ('a','G02',1.0,1),
                                          ('b','G01',1.0,2), ('b','G02',None,1)])
        prep.validate_percentiles(self.con)

    def test_56_null_mentions(self):
        with self.assertRaisesRegex(ValueError, 'Некорректных записей D6'):
            self.build([('a','G01',None,0.0)])

    def test_57_balance_out_of_range(self):
        for value in [-1.01, 1.01]:
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, 'Некорректных записей D6'):
                    self.build([('a','G01',self.n,value)])

    def test_58_validator_detects_corruption(self):
        self.build([('a','G01',self.n,0.1), ('b','G01',self.n,0.2)])
        self.con.execute("UPDATE sentiment SET percentile_global = NULL WHERE gmap_id = 'a'")
        with self.assertRaisesRegex(ValueError, 'Наличие процентилей'):
            prep.validate_percentiles(self.con)


if __name__ == '__main__':
    unittest.main(verbosity=2)
