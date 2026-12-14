"""Изолированные тесты фильтра кухни, B1/B2 и сохранения результатов."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import duckdb
from src import tools, security
from src.schemas import VenueExport
from src.cuisine_config import CUISINE_CATEGORIES, normalize_cuisines

class TestGeneralRanking(unittest.TestCase):
    def setUp(self):
        self.con = duckdb.connect(':memory:')
        self.addCleanup(self.con.close)
        self.con.execute('''CREATE TABLE venues (gmap_id VARCHAR, name VARCHAR, address VARCHAR, BoroName VARCHAR,
            primary_type VARCHAR, cuisine VARCHAR[], price VARCHAR, price_level INTEGER, avg_rating DOUBLE,
            num_of_reviews INTEGER, rating_prior_mean DOUBLE, rating_adjusted DOUBLE, low_review_count BOOLEAN,
            dohmh_match_status VARCHAR, dohmh_reliable BOOLEAN, cluster_name VARCHAR)''')
        self.con.executemany('INSERT INTO venues VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)', [
            ('a','A','NY','Manhattan','Restaurant',['Italian restaurant'],'$$',2,4.8,100,4.2,4.744,False,'High',True,None),
            ('b','B','NY','Manhattan','Restaurant',['Italian restaurant','French restaurant'],'$',1,5.0,10,4.2,4.595,True,'High',True,None),
            ('c','C','NY','Brooklyn','Pizzeria',['Italian restaurant'],'$',1,4.9,300,4.3,4.88,False,'Medium',True,None),
            ('d','D','NY','Manhattan','Restaurant',None,'$',1,4.9,500,4.2,4.886,False,'High',True,None),
            ('e','E','NY','Manhattan','Restaurant',[],'$',1,4.8,100,4.2,4.744,False,'High',True,None),
            ('f','F','NY','Queens','Restaurant',['Japanese restaurant'],'$',1,None,50,4.2,None,False,'High',True,None),
            ('g','G','NY','Manhattan','Restaurant',['French restaurant'],'$',1,4.8,100,4.2,4.744,False,'High',True,None),
            ('h','H','NY','Queens','Cafe',['Chinese restaurant'],'$',1,None,None,4.0,None,None,'High',True,None),
        ])
        self.con.execute('CREATE TABLE sentiment (gmap_id VARCHAR)')
        self.con.execute("INSERT INTO sentiment VALUES ('a')")
        def query(sql, params=None):
            cur = self.con.execute(sql, params or [])
            return [dict(zip([d[0] for d in cur.description], r)) for r in cur.fetchall()]
        p = patch.object(tools, 'query', side_effect=query); p.start(); self.addCleanup(p.stop)
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name) / 'outputs'; self.out.mkdir()
        p = patch.object(security, 'OUTPUT_DIR', self.out); p.start(); self.addCleanup(p.stop)
        self.ctx = SimpleNamespace(deps=tools.AgentDeps())

    def ids(self, result, key='ranked'):
        self.assertNotIn('error', result, result)
        return [r['gmap_id'] for r in result[key]]

    def test_01_canonical_categories(self):
        for name, category in CUISINE_CATEGORIES.items():
            with self.subTest(name=name): self.assertIn(category, normalize_cuisines([category]))

    def test_02_cuisine_or_and(self):
        r = tools.search_venues(borough='Manhattan', venue_types=['Restaurant'], cuisines=['итальянская','French'])
        self.assertEqual(set(self.ids(r,'venues')), {'a','b','g'})
        self.assertEqual(r['total_found'],3)
        self.assertIn('cuisine_note',r)

    def test_03_null_empty(self):
        self.assertEqual(tools.search_venues()['total_found'],8)
        self.assertEqual(set(self.ids(tools.search_venues(cuisines=['Italian']),'venues')), {'a','b','c'})

    def test_04_region(self):
        self.assertEqual(set(self.ids(tools.search_venues(cuisines=['Asian']),'venues')), {'f','h'})

    def test_05_invalid_cuisines(self):
        for value in ([], 'Italian', ['Unknown'], ['Italian','Unknown'], [None], ["' OR 1=1 --"], ['Italian']*11):
            with self.subTest(value=value): self.assertIn('error',tools.search_venues(cuisines=value))

    def test_06_b2_order(self):
        r=tools.rank_best_venues()
        self.assertEqual(self.ids(r),['d','c','a','e','g','b'])
        self.assertEqual((r['total_candidates'],r['eligible_candidates'],r['excluded_candidates']),(8,6,2))
        self.assertEqual([v['rank'] for v in r['ranked']],list(range(1,7)))
        self.assertFalse(r['ranked'][0]['has_sentiment'])
        self.assertTrue(r['ranked'][-1]['low_review_count'])

    def test_07_b1_order(self):
        r=tools.rank_best_venues(ranking_method='b1')
        self.assertEqual(self.ids(r),['d','c','a','e','g','f','b'])
        self.assertEqual(r['eligible_candidates'],7)
        self.assertEqual(r['ranking_method'],'B1')

    def test_08_combined_filters_limit(self):
        r=tools.rank_best_venues(borough='Manhattan',venue_types=['Restaurant'],cuisines=['Italian'],limit=1)
        self.assertEqual(self.ids(r),['a']); self.assertEqual(r['eligible_candidates'],2)
        self.assertEqual(self.ids(tools.rank_best_venues(cuisines=['Italian'],max_price_level=1)),['c','b'])

    def test_09_empty_and_invalid(self):
        self.assertEqual(self.ids(tools.rank_best_venues(cuisines=['Georgian'])),[])
        for kw in ({'ranking_method':'M3'},{'limit':True},{'limit':21},{'cuisines':[]},{'min_rating':0}):
            with self.subTest(kw=kw): self.assertIn('error',tools.rank_best_venues(**kw))

    def test_10_m3_forwarding(self):
        with patch.object(tools,'_rank_candidates',return_value={'ranking_method':'M3','ranked':[]}) as rank:
            r=tools.rank_candidates_tool(self.ctx,{'G04':1},cuisines=['Italian'])
            where, params, *_=rank.call_args.args
            self.assertIn('list_has_any',where); self.assertEqual(params[-1],['Italian restaurant'])
            self.assertIn(r['ranking_id'],self.ctx.deps.ranking_results)

    def test_11_store_and_export_b2(self):
        r=tools.rank_best_venues_tool(self.ctx,cuisines=['Italian'])
        rid=r['ranking_id']; r['ranked'][0]['rating_adjusted']=1.0
        items=[VenueExport(gmap_id=x,reason='Подходит') for x in ['b','c']]
        saved=tools.save_recommendations(self.ctx,items,'b2','json',rid)
        self.assertNotIn('error',saved,saved)
        data=json.loads((self.out/saved['saved']).read_text(encoding='utf-8'))
        self.assertEqual(data['ranking_method'],'B2'); self.assertEqual([x['gmap_id'] for x in data['venues']],['c','b'])
        self.assertEqual(data['venues'][0]['rating_adjusted'],4.88); self.assertIsNone(data['venues'][0]['score'])
        self.assertEqual(data['cuisine_categories'],['Italian restaurant'])

    def test_12_export_b1_csv(self):
        r=tools.rank_best_venues_tool(self.ctx,ranking_method='B1',limit=2)
        items=[VenueExport(gmap_id=x['gmap_id'],reason='Популярное место') for x in reversed(r['ranked'])]
        saved=tools.save_recommendations(self.ctx,items,'b1','csv',r['ranking_id'])
        self.assertNotIn('error',saved,saved)
        with (self.out/saved['saved']).open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
        self.assertEqual([x['gmap_id'] for x in rows],['d','c']); self.assertEqual(rows[0]['ranking_method'],'B1')
        self.assertEqual(rows[0]['num_of_reviews'],'500'); self.assertEqual(rows[0]['score'],'')

    def test_13_registration(self):
        names=[t.name if isinstance(t,tools.Tool) else t.__name__ for t in tools.ALL_TOOLS]
        self.assertEqual(len(names),13); self.assertEqual(len(set(names)),13)
        self.assertIn('rank_best_venues',names)

if __name__=='__main__': unittest.main()
