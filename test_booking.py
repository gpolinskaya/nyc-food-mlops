"""Изолированные тесты демонстрационного бронирования и подтверждений."""
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from src import booking as b, tools as t


class BookingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / 'bookings_eval.duckdb'
        self.venue = {'gmap_id': 'v1', 'name': 'Demo', 'address': 'NY', 'dohmh_reliable': True}
        for p in (patch.object(b, 'BOOKINGS_DB', self.db),
                  patch.dict(os.environ, {'BOOKING_TODAY': '2026-12-01', 'BOOKING_ALLOW_RESET': '0'}),
                  patch.object(b, 'research_query', return_value=[self.venue]),
                  patch.object(b, 'slot_capacity', return_value=8)):
            p.start()
            self.addCleanup(p.stop)
        self.args = ('v1', '2026-12-02', '19:00', 4, 'Guest')
        self.params = dict(zip(('gmap_id', 'date', 'time', 'party_size', 'guest_name'), self.args))

    def create(self, guest='Guest', party=4):
        return b.create_booking(*self.args[:3], party, guest)

    def count(self, table):
        with b._transaction() as con:
            return con.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]

    def ctx(self, approved=True, args=None, method='book_table'):
        deps = t.AgentDeps()
        if approved:
            deps.approved['call1'] = t.operation_params(method, self.params if args is None else args)
        return SimpleNamespace(tool_call_approved=approved, tool_call_id='call1', deps=deps)

    def test_01_slots(self):
        slots = b.all_slots()
        self.assertEqual((len(slots), slots[0], slots[-1]), (23, '11:00', '22:00'))

    def test_02_dates(self):
        for value in ('2026-11-30', '2027-02-01', '20261202', '2026-02-30', None):
            with self.subTest(value=value):
                self.assertTrue(b.validate_request('v1', value, '19:00', 4)[0])
        self.assertFalse(b.validate_request('v1', '2027-01-30', '19:00', 4)[0])

    def test_03_time(self):
        for value in ('22:30', '19:15', '9:00', '19:00 ', None):
            self.assertTrue(b.validate_request('v1', self.args[1], value, 4)[0])

    def test_04_party(self):
        for value in (True, False, 0, 21, 4.0, '4', None):
            self.assertTrue(b.validate_request(*self.args[:3], value)[0])
        self.assertFalse(b.validate_request(*self.args[:3], 20)[0])

    def test_05_guest(self):
        for value in (None, 123, '', ' ', 'x'*61, 'a\nb'):
            self.assertTrue(b.validate_request(*self.args[:4], value)[0])

    def test_06_unknown_venue(self):
        with patch.object(b, 'research_query', return_value=[]):
            self.assertFalse(b.check_availability(*self.args[:4])['available'])
        with patch.object(b, 'research_query', return_value=[self.venue]*2):
            self.assertTrue(b.validate_request(*self.args)[0])

    def test_07_availability(self):
        a = b.check_availability(*self.args[:4])
        self.assertEqual(a, b.check_availability(*self.args[:4]))
        self.assertTrue(a['available'] and a['demo'])
        self.assertEqual(a['free_seats'], 8)
        self.assertIn('имитация', a['note'])

    def test_08_create_and_audit(self):
        a = self.create()
        self.assertEqual(a['status'], 'confirmed')
        self.assertEqual(a['booking_id'], 'DEMO-00001')
        self.assertTrue(a['demo'])
        self.assertEqual(self.count('bookings'), 1)
        with b._transaction() as con:
            event, details = con.execute('SELECT event, details FROM booking_events').fetchone()
        self.assertEqual(event, 'created')
        self.assertNotIn('guest_name', details)

    def test_09_duplicate(self):
        a = self.create()
        z = self.create(' guest ')
        self.assertEqual(z['status'], 'already_exists')
        self.assertEqual(z['booking_id'], a['booking_id'])
        self.assertEqual(self.count('bookings'), 1)
        self.assertEqual(self.count('booking_events'), 2)

    def test_10_capacity_and_recheck(self):
        self.assertTrue(b.check_availability(*self.args[:4])['available'])
        self.create('Other', 8)
        self.assertEqual(self.create()['status'], 'rejected')
        self.assertEqual(self.count('bookings'), 1)
        self.assertEqual(b.check_availability(*self.args[:4])['free_seats'], 0)

    def test_11_alternatives(self):
        self.create('Other', 8)
        a = b.check_availability(*self.args[:4])
        self.assertFalse(a['available'])
        self.assertEqual(a['alternative_times'], ['18:30', '19:30', '18:00', '20:00'])
        self.assertEqual(self.count('bookings'), 1)

    def test_12_cancel_and_repeat(self):
        bid = self.create()['booking_id']
        self.assertEqual(b.cancel(bid)['status'], 'cancelled')
        self.assertEqual(b.cancel(bid)['status'], 'already_cancelled')
        self.assertEqual(b.check_availability(*self.args[:4])['free_seats'], 8)
        self.assertEqual(self.count('bookings'), 1)
        self.assertEqual(self.count('booking_events'), 3)

    def test_13_rebook(self):
        a = self.create()
        b.cancel(a['booking_id'])
        z = self.create()
        self.assertEqual(z['status'], 'confirmed')
        self.assertNotEqual(a['booking_id'], z['booking_id'])

    def test_14_cancel_invalid(self):
        self.assertEqual(b.cancel('DEMO-99999')['status'], 'not_found')
        self.assertEqual(b.cancel(None)['status'], 'rejected')
        self.assertEqual(self.count('bookings'), 0)

    def test_15_precheck(self):
        self.assertEqual(b.precheck('book_table', t.operation_params('book_table', self.params)), [])
        for args in ({}, {**self.params, 'party_size': True}, {**self.params, 'guest_name': None}):
            self.assertTrue(b.precheck('book_table', args))
        self.assertTrue(b.precheck('unknown', self.params))
        self.assertEqual(self.count('bookings'), 0)

    def test_16_listing(self):
        a = self.create('Alice')
        self.create('Bob')
        b.cancel(a['booking_id'])
        self.assertEqual(len(b.list_all()['bookings']), 1)
        self.assertEqual(len(b.list_all(' alice ', True)['bookings']), 1)
        self.assertEqual(len(b.list_all(include_cancelled=True)['bookings']), 2)
        self.assertIn('error', b.list_all('', True))
        self.assertIn('error', b.list_all(include_cancelled='yes'))

    def test_17_no_approval(self):
        self.assertEqual(t.book_table(self.ctx(False), **self.params)['status'], 'rejected')
        self.assertEqual(self.count('bookings'), 0)

    def test_18_changed_parameters(self):
        for field, value in [('gmap_id','v2'), ('date','2026-12-03'), ('time','19:30'), ('party_size',5), ('guest_name','Other')]:
            with self.subTest(field=field):
                self.assertEqual(t.book_table(self.ctx(), **{**self.params,field:value})['status'], 'rejected')
        self.assertEqual(self.count('bookings'), 0)

    def test_19_one_time_approval(self):
        ctx = self.ctx()
        self.assertEqual(t.book_table(ctx, **self.params)['status'], 'confirmed')
        self.assertEqual(t.book_table(ctx, **self.params)['status'], 'rejected')
        self.assertEqual(self.count('bookings'), 1)

    def test_20_cancel_approval(self):
        bid = self.create()['booking_id']
        self.assertEqual(t.cancel_booking(self.ctx(False), bid)['status'], 'rejected')
        ctx = self.ctx(args={'booking_id':bid}, method='cancel_booking')
        self.assertEqual(t.cancel_booking(ctx,bid)['status'], 'cancelled')
        self.assertEqual(t.cancel_booking(ctx,bid)['status'], 'rejected')

    def test_21_create_rollback(self):
        with patch.object(b, '_log', side_effect=RuntimeError('audit failed')):
            with self.assertRaises(RuntimeError):
                self.create()
        self.assertEqual(self.count('bookings'), 0)
        self.assertEqual(self.count('booking_events'), 0)

    def test_22_cancel_rollback(self):
        bid = self.create()['booking_id']
        with patch.object(b, '_log', side_effect=RuntimeError('audit failed')):
            with self.assertRaises(RuntimeError):
                b.cancel(bid)
        self.assertEqual(b.list_all()['bookings'][0]['status'], 'confirmed')
        self.assertEqual(self.count('booking_events'), 1)

    def test_23_concurrent_requests(self):
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda name:self.create(name,8), ['Alice','Bob']))
        self.assertEqual(sorted(r['status'] for r in results), ['confirmed','rejected'])
        self.assertEqual(self.count('bookings'), 1)

    def test_24_protect_research_and_reset(self):
        with patch.object(b, 'BOOKINGS_DB', b.PROJECT_DIR/'data'/'nyc_food.duckdb'):
            with self.assertRaises(ValueError):
                b.connect()
        self.create()
        with self.assertRaises(ValueError):
            b.reset_bookings()
        self.assertTrue(self.db.exists())
        with patch.dict(os.environ, {'BOOKING_ALLOW_RESET':'1'}):
            b.reset_bookings()
        self.assertFalse(self.db.exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
