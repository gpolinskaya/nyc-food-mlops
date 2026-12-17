"""API contract tests without network, registry, database or LLM."""
import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import create_app


class StubRanker:
    def predict(self, frame):
        q = json.loads(frame.iloc[0]['request_json'])
        if q['borough'] == 'invalid':
            result = {'error': 'Invalid borough'}
        elif q['borough'] == 'unavailable':
            raise RuntimeError('Internal error')
        else:
            result = {'ranked': [], 'returned': 0, 'total_candidates': 0,
                      'ranking_method': q['ranking_method']}
        return pd.DataFrame({'result_json': [json.dumps(result)]})


@pytest.fixture
def client():
    with TestClient(create_app(lambda: (StubRanker(), '1'))) as c:
        yield c


def test_rank_success(client):
    r = client.post('/rank', json={'ranking_method': 'B2', 'limit': 5})
    assert r.status_code == 200
    assert r.json()['model_version'] == '1'
    assert r.json()['result']['returned'] == 0
    assert r.headers['X-Request-ID']


def test_rank_b1(client):
    assert client.post('/rank', json={'ranking_method': 'B1'}).json()['result']['ranking_method'] == 'B1'


@pytest.mark.parametrize('payload', [{'limit': 0}, {'limit': '5'}, {'ranking_method': 'M3'}, {'unknown': 1}])
def test_rank_invalid_schema(client, payload):
    assert client.post('/rank', json=payload).status_code == 422


def test_rank_invalid_filter(client):
    assert client.post('/rank', json={'borough': 'invalid'}).status_code == 422


def test_rank_unavailable(client):
    r = client.post('/rank', json={'borough': 'unavailable'})
    assert r.status_code == 503
    assert r.json()['detail'] == 'Ranking model unavailable'


def test_service_routes(client):
    assert client.get('/health').json() == {'status': 'ok', 'model_version': '1'}
    assert client.get('/version').json()['model_version'] == '1'
    r = client.post('/predict', json={'limit': 5})
    assert r.status_code == 200 and r.headers['X-Request-ID']
    assert r.json()['model_version'] == '1'


def test_empty_requests_never_call_model():
    from unittest.mock import Mock
    model = Mock()
    with TestClient(create_app(lambda: (model, '1'))) as c:
        for path in ('/predict', '/rank'):
            for data in (None, {}, {'borough': None}):
                assert c.post(path, json=data).status_code == 422
    model.predict.assert_not_called()
