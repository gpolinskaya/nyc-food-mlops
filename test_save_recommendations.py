"""Isolated regression tests for recommendation export. Run from project root."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import duckdb
from pydantic import ValidationError
from src import tools, security
from src.schemas import Venue, VenueExport


class TestSaveRecommendations(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name) / 'outputs'
        self.out.mkdir()
        self.con = duckdb.connect(':memory:')
        self.addCleanup(self.con.close)
        self.con.execute('''CREATE TABLE venues (
            gmap_id VARCHAR, name VARCHAR, address VARCHAR, BoroName VARCHAR,
            primary_type VARCHAR, price VARCHAR, avg_rating DOUBLE,
            num_of_reviews INTEGER, dohmh_match_status VARCHAR, dohmh_reliable BOOLEAN
        )''')
        self.con.executemany('INSERT INTO venues VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)', [
            ('v1', 'Ресторан', '10 Main St', 'Manhattan', 'Restaurant', '$$', 4.2, 123, 'matched', True),
            ('v2', '=1+1', '20 Main St', 'Brooklyn', 'Cafe', None, 3.8, 42, 'unmatched', False),
            ('v3', 'Third', '30 Main St', 'Queens', 'Cafe', '$', None, 0, 'unmatched', False),
        ])
        self.calls = 0
        def query(sql, params=None):
            self.calls += 1
            cursor = self.con.execute(sql, params or [])
            names = [d[0] for d in cursor.description]
            return [dict(zip(names, row)) for row in cursor.fetchall()]
        p = patch.object(tools, 'query', side_effect=query)
        p.start(); self.addCleanup(p.stop)
        p = patch.object(security, 'OUTPUT_DIR', self.out)
        p.start(); self.addCleanup(p.stop)
        self.deps = tools.AgentDeps()
        self.ctx = SimpleNamespace(deps=self.deps)
        self.items = [VenueExport(gmap_id='v2', reason='Подходит'), VenueExport(gmap_id='v1', reason='Тихое место')]
        self.ranking = tools._store_ranking_result(self.deps, {
            'weights_used': {'G02': 1.0}, 'priority_groups': ['G02'],
            'ranked': [
                {'gmap_id':'v1', 'rank':1, 'score':0.9166546051044531, 'coverage':1.0,
                 'components':{'G02':{'mentions':10}}, 'missing_groups':[], 'missing_priority_groups':[]},
                {'gmap_id':'v2', 'rank':2, 'score':0.5, 'coverage':0.5,
                 'components':{}, 'missing_groups':['G04'], 'missing_priority_groups':[]},
            ]})
        self.rid = self.ranking['ranking_id']

    def save(self, name='test', fmt='csv', items=None, rid=None):
        return tools.save_recommendations(self.ctx, self.items if items is None else items, name, fmt, rid)

    def read_csv(self, result):
        self.assertNotIn('error', result, result)
        with (self.out / result['saved']).open(encoding='utf-8-sig', newline='') as f:
            return list(csv.DictReader(f))

    def read_json(self, result):
        self.assertNotIn('error', result, result)
        return json.loads((self.out / result['saved']).read_text(encoding='utf-8'))

    def assert_rejected(self, result):
        self.assertIn('error', result, result)
        self.assertEqual(list(self.out.iterdir()), [])

    def test_01_csv_structure(self):
        r = self.save(); rows = self.read_csv(r)
        self.assertEqual(r['rows'], 2)
        self.assertEqual(set(rows[0]), {'rank','gmap_id','name','address','borough','primary_type','price','avg_rating','num_of_reviews','dohmh_match_status','dohmh_reliable','score','coverage','reason'})
        self.assertEqual(r['file_format'], 'csv')

    def test_02_csv_encoding(self):
        r = self.save(); rows = self.read_csv(r)
        self.assertTrue((self.out/r['saved']).read_bytes().startswith(b'\xef\xbb\xbf'))
        self.assertEqual(rows[1]['name'], 'Ресторан')
        self.assertEqual(rows[1]['reason'], 'Тихое место')

    def test_03_unranked_csv(self):
        rows = self.read_csv(self.save())
        self.assertEqual([r['gmap_id'] for r in rows], ['v2','v1'])
        for r in rows:
            self.assertEqual([r[k] for k in ('rank','score','coverage')], ['', '', ''])

    def test_04_unranked_json(self):
        p = self.read_json(self.save(fmt='json'))
        for k in ('ranking_id','weights_used','priority_groups'):
            self.assertIsNone(p[k])
        for r in p['venues']:
            for k in ('rank','score','coverage'): self.assertIsNone(r[k])
            self.assertNotIn('components', r)

    def test_05_ranked_csv_exact(self):
        rows = self.read_csv(self.save(rid=self.rid))
        self.assertEqual([r['gmap_id'] for r in rows], ['v1','v2'])
        for r, expected in zip(rows, self.ranking['ranked']):
            self.assertEqual(float(r['score']), expected['score'])
            self.assertEqual(float(r['coverage']), expected['coverage'])
            self.assertEqual(int(r['rank']), expected['rank'])

    def test_06_ranked_json_exact(self):
        p = self.read_json(self.save(fmt='json', rid=self.rid))
        self.assertEqual(p['ranking_id'], self.rid)
        self.assertEqual(p['weights_used'], self.ranking['weights_used'])
        self.assertEqual(p['priority_groups'], ['G02'])
        for r, expected in zip(p['venues'], self.ranking['ranked']):
            for k in ('gmap_id','rank','score','coverage','components','missing_groups','missing_priority_groups'):
                self.assertEqual(r[k], expected[k])

    def test_07_second_ranking(self):
        other = tools._store_ranking_result(self.deps, {'ranked':[{'gmap_id':'v1','rank':1,'score':0.2,'coverage':0.5}]})
        p = self.read_json(self.save(fmt='json',items=[self.items[1]],rid=other['ranking_id']))
        self.assertEqual(p['venues'][0]['score'], 0.2)
        self.assertEqual(self.deps.ranking_results[self.rid]['ranked'][0]['score'], 0.9166546051044531)

    def test_08_subset_preserves_rank(self):
        p = self.read_json(self.save(fmt='json',items=[self.items[0]],rid=self.rid))
        self.assertEqual(p['venues'][0]['rank'], 2)

    def test_09_db_facts(self):
        p = self.read_json(self.save(fmt='json',rid=self.rid))
        r = p['venues'][0]
        self.assertEqual((r['name'],r['address'],r['borough'],r['avg_rating'],r['num_of_reviews'],r['dohmh_reliable']), ('Ресторан','10 Main St','Manhattan',4.2,123,True))

    def test_10_one_query(self):
        self.read_csv(self.save())
        self.assertEqual(self.calls, 1)

    def test_11_normalized_format(self):
        r = self.save(fmt=' JSON ')
        self.read_json(r)
        self.assertEqual(r['file_format'], 'json')
        self.assertTrue(r['saved'].endswith('.json'))

    def test_12_empty_list(self): self.assert_rejected(self.save(items=[]))
    def test_13_wrong_list(self): self.assert_rejected(self.save(items=tuple(self.items)))
    def test_14_too_many(self): self.assert_rejected(self.save(items=[self.items[0]]*201))
    def test_15_duplicate(self): self.assert_rejected(self.save(items=[self.items[0]]*2))
    def test_16_unknown_venue(self): self.assert_rejected(self.save(items=[VenueExport(gmap_id='unknown',reason='x')]))
    def test_17_wrong_item(self): self.assert_rejected(self.save(items=[{'gmap_id':'v1','reason':'x'}]))
    def test_18_unknown_ranking(self): self.assert_rejected(self.save(rid='unknown'))
    def test_19_wrong_ranking_type(self): self.assert_rejected(self.save(rid=123))
    def test_20_not_in_ranking(self): self.assert_rejected(self.save(items=[VenueExport(gmap_id='v3',reason='x')],rid=self.rid))
    def test_21_invalid_format(self): self.assert_rejected(self.save(fmt='xlsx'))
    def test_22_invalid_format_type(self): self.assert_rejected(self.save(fmt=None))
    def test_23_invalid_names(self):
        for name in ('../escape','..\\escape','CON','bad/name','bad\\name','bad.exe',''):
            with self.subTest(name=name): self.assert_rejected(self.save(name=name))
        self.assertEqual(list(Path(self.tmp.name).iterdir()), [self.out])

    def test_24_invalid_name_type(self): self.assert_rejected(self.save(name=123))

    def test_25_csv_injection(self):
        rows = self.read_csv(self.save(items=[VenueExport(gmap_id='v2',reason='=SUM(1,2)')]))
        self.assertEqual(rows[0]['name'], "'=1+1")
        self.assertEqual(rows[0]['reason'], "'=SUM(1,2)")
        self.assertEqual(float(rows[0]['avg_rating']), 3.8)

    def test_26_json_preserves_strings(self):
        p = self.read_json(self.save(fmt='json',items=[VenueExport(gmap_id='v2',reason='=SUM(1,2)')]))
        self.assertEqual(p['venues'][0]['name'], '=1+1')
        self.assertEqual(p['venues'][0]['reason'], '=SUM(1,2)')

    def test_27_csv_escaping(self):
        text = 'Text, "quoted"\nsecond line'
        rows = self.read_csv(self.save(items=[VenueExport(gmap_id='v1',reason=text)]))
        self.assertEqual(rows[0]['reason'], text)

    def test_28_no_overwrite(self):
        r = self.save(); self.assertNotIn('error',r,r)
        path = self.out/r['saved']; before = path.read_bytes()
        self.assertIn('error', self.save(items=[self.items[0]]))
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(list(self.out.iterdir()), [path])

    def test_29_link_failure_cleanup(self):
        with patch('os.link', side_effect=OSError('simulated link failure')):
            self.assert_rejected(self.save())

    def test_30_write_failure_cleanup(self):
        with patch('os.fsync', side_effect=OSError('simulated sync failure')):
            self.assert_rejected(self.save())

    def test_31_json_serialization_failure(self):
        with patch('json.dump', side_effect=ValueError('simulated serialization failure')):
            self.assert_rejected(self.save(fmt='json'))

    def test_32_no_temp_files_after_success(self):
        r = self.save(); self.assertNotIn('error',r,r)
        self.assertEqual([p.name for p in self.out.iterdir()], [r['saved']])

    def test_33_publish_race(self):
        def competing_writer(src, dst):
            Path(dst).write_bytes(b'other writer')
            raise FileExistsError('simulated concurrent publication')
        with patch('os.link', side_effect=competing_writer):
            r = self.save()
        self.assertIn('error', r)
        self.assertEqual((self.out/'test.csv').read_bytes(), b'other writer')
        self.assertEqual(len(list(self.out.iterdir())), 1)

    def test_34_duplicate_db_id(self):
        self.con.execute("INSERT INTO venues SELECT * FROM venues WHERE gmap_id='v1'")
        self.assert_rejected(self.save())

    def test_35_null_fields(self):
        p = self.read_json(self.save(fmt='json',items=[VenueExport(gmap_id='v3',reason='x')]))
        self.assertIsNone(p['venues'][0]['avg_rating'])
        self.assertEqual(p['venues'][0]['num_of_reviews'], 0)

    def test_36_limitations(self):
        r = self.save(fmt='json'); p = self.read_json(r)
        self.assertTrue(p['data_limitations'])
        self.assertEqual(r['data_limitations'],p['data_limitations'])

    def test_37_export_schema(self):
        for kwargs in ({'score':0.8},{'name':'fake'},{'rank':1},{'coverage':1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValidationError):
                VenueExport(gmap_id='v1',reason='x',**kwargs)
        for gmap_id, reason in (('', 'x'),(' '*5,'x'),('x',''),('x',' '*5),('x'*201,'x'),('x','x'*2001)):
            with self.subTest(gmap_id=gmap_id[:10],reason=reason[:10]), self.assertRaises(ValidationError):
                VenueExport(gmap_id=gmap_id,reason=reason)

    def test_38_score_schema(self):
        for score in (-0.1,1.1,float('nan'),float('inf')):
            with self.subTest(score=score), self.assertRaises(ValidationError):
                Venue(gmap_id='v1',name='Venue',reason='x',score=score)
        for score in (0.0,1.0,None):
            self.assertEqual(Venue(gmap_id='v1',name='Venue',reason='x',score=score).score,score)

    def test_39_sql_injection(self):
        self.assert_rejected(self.save(items=[VenueExport(gmap_id="v1' OR '1'='1",reason='x')]))
        self.assertEqual(self.con.execute('SELECT count(*) FROM venues').fetchone()[0],3)


if __name__ == '__main__':
    unittest.main(verbosity=2)
