"""Isolated B2 tests. Run from project root: python test_build_adjusted_ratings.py"""
import unittest
import duckdb
from scripts import prepare_data as prep
from src.ranking_config import RATING_SMOOTHING_M, LOW_REVIEW_COUNT_THRESHOLD


class BuildAdjustedRatingsTests(unittest.TestCase):
    def setUp(self):
        self.con = duckdb.connect(':memory:')
        self.addCleanup(self.con.close)
        self.con.execute('''CREATE TABLE venues (
            gmap_id VARCHAR, primary_type VARCHAR,
            avg_rating DOUBLE, num_of_reviews DOUBLE, name VARCHAR)''')

    def build(self, rows):
        if rows:
            self.con.executemany('INSERT INTO venues VALUES (?, ?, ?, ?, ?)',
                                 [(*r, 'Name ' + r[0]) for r in rows])
        prep.build_adjusted_ratings(self.con)

    def results(self):
        return {r[0]: r[1:] for r in self.con.execute('''
            SELECT gmap_id, rating_prior_mean, rating_adjusted, low_review_count
            FROM venues ORDER BY gmap_id''').fetchall()}

    def fixture(self):
        self.build([('a','Restaurant',5,10), ('b','Restaurant',3,100),
                    ('c','Cafe',4,50), ('d','Restaurant',None,20),
                    ('e','Restaurant',4,0), ('f','Cafe',4,None)])

    def test_formula(self):
        self.fixture()
        m = RATING_SMOOTHING_M
        self.assertAlmostEqual(self.results()['a'][1], (50+4*m)/(10+m), places=12)
        self.assertAlmostEqual(self.results()['b'][1], (300+4*m)/(100+m), places=12)
        prep.validate_adjusted_ratings(self.con)

    def test_type_priors_unweighted(self):
        self.build([('a','Restaurant',5,10),('b','Restaurant',3,10000),('c','Cafe',2,5)])
        r = self.results()
        self.assertEqual([r[x][0] for x in 'abc'], [4,4,2])

    def test_prior_includes_ratings_with_missing_or_zero_count(self):
        self.build([('a','Cafe',5,20),('b','Cafe',3,0),('c','Cafe',4,None)])
        self.assertEqual(self.results()['a'][0],4)
        prep.validate_adjusted_ratings(self.con)

    def test_missing_inputs(self):
        self.fixture()
        for key in 'def':
            self.assertIsNone(self.results()[key][1])
        self.assertIsNone(self.results()['f'][2])
        self.assertTrue(self.results()['e'][2])
        prep.validate_adjusted_ratings(self.con)

    def test_all_ratings_missing(self):
        self.build([('a','Cafe',None,20),('b','Cafe',None,None)])
        self.assertEqual(self.results(), {'a':(None,None,True),'b':(None,None,None)})
        prep.validate_adjusted_ratings(self.con)

    def test_review_threshold(self):
        n=LOW_REVIEW_COUNT_THRESHOLD
        self.build([('a','Cafe',4,n-1),('b','Cafe',4,n),('c','Cafe',4,n+1)])
        self.assertEqual([self.results()[x][2] for x in 'abc'],[True,False,False])

    def test_shrinkage_direction(self):
        self.fixture()
        r=self.results()
        self.assertTrue(4 < r['a'][1] < 5)
        self.assertTrue(3 < r['b'][1] < 4)

    def test_more_reviews_less_shrinkage(self):
        self.build([('a','Cafe',5,5),('b','Cafe',5,1000),('c','Cafe',2,100)])
        r=self.results()
        self.assertGreater(r['b'][1],r['a'][1])

    def test_rating_boundaries(self):
        self.build([('a','Cafe',1,1),('b','Restaurant',5,1)])
        self.assertAlmostEqual(self.results()['a'][1],1)
        self.assertAlmostEqual(self.results()['b'][1],5)
        prep.validate_adjusted_ratings(self.con)

    def test_repeat_build(self):
        self.fixture()
        old=self.results()
        prep.build_adjusted_ratings(self.con)
        self.assertEqual(old,self.results())
        cols=[r[0] for r in self.con.execute('DESCRIBE venues').fetchall()]
        self.assertEqual(len(cols),8)
        prep.validate_adjusted_ratings(self.con)

    def test_original_columns_preserved(self):
        self.fixture()
        self.assertEqual(self.con.execute("SELECT primary_type,avg_rating,num_of_reviews,name FROM venues WHERE gmap_id='a'").fetchone(), ('Restaurant',5,10,'Name a'))
        self.assertEqual(len(self.results()),6)

    def test_empty_table(self):
        self.build([])
        self.assertEqual(self.results(),{})
        prep.validate_adjusted_ratings(self.con)

    def test_invalid_rating(self):
        for value in (0,6,float('nan'),float('inf'),-float('inf')):
            with self.subTest(value=value):
                self.con.execute('DELETE FROM venues')
                with self.assertRaises(ValueError):
                    self.build([('a','Cafe',value,10)])

    def test_invalid_count(self):
        for value in (-1,1.5,float('nan'),float('inf'),-float('inf')):
            with self.subTest(value=value):
                self.con.execute('DELETE FROM venues')
                with self.assertRaises(ValueError):
                    self.build([('a','Cafe',4,value)])

    def test_invalid_type(self):
        for value in (None,'','   '):
            with self.subTest(value=value):
                self.con.execute('DELETE FROM venues')
                with self.assertRaises(ValueError):
                    self.build([('a',value,4,10)])

    def corrupt(self, column, expression, key='a'):
        self.fixture()
        self.con.execute(f'UPDATE venues SET {column} = {expression} WHERE gmap_id = ?', [key])
        with self.assertRaises(ValueError):
            prep.validate_adjusted_ratings(self.con)

    def test_detect_prior_out_of_range(self):
        self.corrupt('rating_prior_mean','6')

    def test_detect_wrong_prior(self):
        self.corrupt('rating_prior_mean','4.1')

    def test_detect_missing_prior(self):
        self.corrupt('rating_prior_mean','NULL')

    def test_detect_unjustified_rating(self):
        self.corrupt('rating_adjusted','4','d')

    def test_detect_missing_rating(self):
        self.corrupt('rating_adjusted','NULL')

    def test_detect_nonfinite_rating(self):
        self.corrupt('rating_adjusted',"CAST('NaN' AS DOUBLE)")

    def test_detect_out_of_range_rating(self):
        self.corrupt('rating_adjusted','6')

    def test_detect_wrong_formula(self):
        self.corrupt('rating_adjusted','4.1')

    def test_detect_wrong_low_review_flag(self):
        self.corrupt('low_review_count','FALSE')

    def test_detect_missing_low_review_flag(self):
        self.corrupt('low_review_count','NULL')


if __name__ == '__main__':
    unittest.main(verbosity=2)
