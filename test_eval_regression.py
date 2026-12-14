import unittest
import json
from unittest.mock import patch
from types import SimpleNamespace as NS
import duckdb
from pydantic_core import to_json
from src import database
from src.agent import validate_answer
from src.schemas import AgentAnswer, Venue
from src.tools import AgentDeps

class TestEvalRegression(unittest.TestCase):
    def test_native_list(self):
        with duckdb.connect(':memory:') as con, patch.object(database, 'get_connection', return_value=con):
            rows = database.query("SELECT ['Italian restaurant'] AS cuisine UNION ALL SELECT [] UNION ALL SELECT NULL")
            self.assertEqual([r['cuisine'] for r in rows], [['Italian restaurant'], [], None])
            to_json(rows)
            json.dumps(rows, allow_nan=False)
    def test_native_date(self):
        with duckdb.connect(':memory:') as con, patch.object(database, 'get_connection', return_value=con):
            rows = database.query("SELECT DATE '2026-01-01' AS d, 4.2::DECIMAL(3,1) AS rating, 'NaN'::DOUBLE AS missing")
            self.assertEqual(rows, [{'d':'2026-01-01','rating':4.2,'missing':None}])
            to_json(rows)
    def test_booking_venue(self):
        data = {'gmap_id':'a','venue_name':'A','demo':True,'status':'confirmed','booking_id':'DEMO-00001'}
        messages = [NS(parts=[NS(part_kind='tool-return',tool_name='book_table',content=data)])]
        answer = AgentAnswer(answer='test',venues=[Venue(gmap_id='a',name='wrong',reason='test')],booking_ids=['DEMO-00001'])
        out = validate_answer(answer,AgentDeps(),messages,messages)
        self.assertEqual(out.venues[0].name,'A')
        self.assertEqual(out.booking_ids,['DEMO-00001'])
    def test_availability_venue(self):
        data = {'gmap_id':'a','venue_name':'A','demo':True,'available':False}
        messages = [NS(parts=[NS(part_kind='tool-return',tool_name='check_availability',content=data)])]
        answer = AgentAnswer(answer='test',venues=[Venue(gmap_id='a',name='wrong',reason='test')])
        out = validate_answer(answer,AgentDeps(),messages,messages)
        self.assertEqual(out.venues[0].name,'A')
        self.assertEqual(out.booking_ids,[])

if __name__ == '__main__': unittest.main()
