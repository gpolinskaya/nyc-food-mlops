"""Чистые регрессии проверок выполнения запроса: без Pydantic AI, DuckDB и LLM."""
from types import SimpleNamespace as NS
import pytest
from src import security
from src.task_contract import TaskContract, build_contract, check_contract, current_returns


def state(**kwargs):
    return NS(contract_retries=[], booking_denied=False, booking_rejected=False, **kwargs)


def answer(ids=(), ranking_id=None, saved_file=None, needs_clarification=False, booking_ids=()):
    return NS(venues=[NS(gmap_id=i) for i in ids], ranking_id=ranking_id, saved_file=saved_file,
              needs_clarification=needs_clarification, booking_ids=list(booking_ids))


def returned(name, content, retry=False):
    return NS(parts=[NS(part_kind='tool-return', tool_name=name, content=content, retry=retry)])


def rank(ids=('a', 'b', 'c', 'd'), eligible=4):
    return dict(ranking_id='r', eligible_candidates=eligible, ranked=[dict(gmap_id=i) for i in ids])


def test_repeated_violation_never_passes():
    c, st, r = TaskContract(exact_count=3), state(), rank()
    for _ in range(4):
        assert check_contract(c, answer(['a'], 'r'), r, [], st)
    assert st.contract_retries == ['exact_count'] * 4
    assert check_contract(c, answer(['a', 'b', 'c'], 'r'), r, [], st) is None


def test_missing_ranking_id_does_not_bypass_count():
    r = rank()
    assert check_contract(TaskContract(exact_count=3), answer(['a', 'b', 'c']), None,
                          [returned('rank_best_venues', r)], state())


def test_no_ranking_or_search_does_not_pass_empty_answer():
    assert check_contract(TaskContract(exact_count=3), answer(), None, [], state())


def test_arbitrary_subset_not_top_n():
    assert check_contract(TaskContract(exact_count=3), answer(['a', 'b', 'd'], 'r'), rank(), [], state())


def test_verified_shortage_allows_fewer_results():
    r = rank(('a', 'b'), 2)
    assert check_contract(TaskContract(exact_count=3), answer(['a', 'b'], 'r'), r, [], state()) is None


def test_smaller_tool_limit_not_shortage():
    r = rank(('a',), 4)
    assert check_contract(TaskContract(exact_count=3), answer(['a'], 'r'), r, [], state())


def test_search_shortage_allows_fewer_results():
    msg = returned('search_venues', {'total_found': 2, 'venues': [{'gmap_id': 'a'}, {'gmap_id': 'b'}]})
    assert check_contract(TaskContract(exact_count=3), answer(['a', 'b']), None, [msg], state()) is None


def test_unnecessary_clarification_does_not_hide_short_answer():
    assert check_contract(TaskContract(exact_count=3), answer(needs_clarification=True), rank(), [], state())


def test_max_count_always_checked():
    assert check_contract(TaskContract(max_count=2), answer(['a', 'b', 'c'], needs_clarification=True), None, [], state())


@pytest.mark.parametrize('query, expected', [('Назови до 3 лучших ресторанов', (None, 3)),
    ('Назови 3 заведения с хорошей атмосферой', (3, None)), ('Бюджет до 3 долларов', (None, None)),
    ('Забронируй стол на ровно 3 гостя', (None, None))])
def test_count_parser(query, expected):
    c = build_contract(query)
    assert (c.exact_count, c.max_count) == expected


def test_read_only_booking_query_not_creation():
    c = build_contract('Проверь возможность брони на 2026-12-10 в 11:00, 2 гостя, имя Eval Guest.')
    assert not c.booking_requested


def test_booking_confirmation_only_not_enough():
    c = TaskContract(booking_requested=True, booking_params_complete=True)
    avail = returned('check_availability', {'available': True, 'gmap_id': 'a', 'date': '2026-12-10', 'time': '11:00', 'party_size': 2})
    assert check_contract(c, answer(needs_clarification=True), None, [avail], state())


def test_explicit_denial_ends_booking_without_retry():
    st = state(); st.booking_denied = True
    c = TaskContract(booking_requested=True, booking_params_complete=True)
    assert check_contract(c, answer(), None, [returned('check_availability', {'available': True})], st) is None


def test_successful_booking_requires_actual_result():
    c = TaskContract(booking_requested=True, booking_params_complete=True)
    msg = returned('book_table', {'demo': True, 'status': 'confirmed', 'booking_id': 'DEMO-00001'})
    assert check_contract(c, answer(booking_ids=['DEMO-00001']), None, [msg], state()) is None
    assert check_contract(c, answer(booking_ids=['DEMO-00001']), None, [], state())


def test_save_requires_existing_file_and_successful_return(monkeypatch, tmp_path):
    monkeypatch.setattr(security, 'OUTPUT_DIR', tmp_path)
    c, a = build_contract('Сохрани подборку в out.json'), answer(saved_file='out.json')
    ok = returned('save_recommendations', {'saved': 'out.json'})
    assert check_contract(c, a, None, [ok], state())
    (tmp_path / 'out.json').write_text('{}', encoding='utf-8')
    assert check_contract(c, a, None, [ok], state()) is None
    assert check_contract(c, a, None, [returned('save_recommendations', {'error': 'failure', 'saved': 'out.json'})], state())
    assert check_contract(c, a, None, [returned('save_recommendations', {'saved': 'out.json'}, retry=True)], state())


def test_wrong_filename_not_success(monkeypatch, tmp_path):
    monkeypatch.setattr(security, 'OUTPUT_DIR', tmp_path)
    (tmp_path / 'wrong.json').write_text('{}', encoding='utf-8')
    assert check_contract(build_contract('Сохрани в out.json'), answer(saved_file='wrong.json'), None,
                          [returned('save_recommendations', {'saved': 'wrong.json'})], state())


def test_unsafe_path_not_required():
    assert not build_contract('Сохрани в ../escape.json').save_requested


def test_blocked_returns_are_not_actual_results():
    messages = [returned('rank_best_venues', {'repeated_call': True}),
                returned('rank_best_venues', {'recovery_mode': True}),
                returned('rank_best_venues', {'ranking_id': 'r'}, retry=True),
                returned('rank_best_venues', {'ranking_id': 'r'})]
    assert list(current_returns(messages)) == [('rank_best_venues', {'ranking_id': 'r'})]
