"""Smoke test of the running API and real registered ranking package."""
import argparse
import httpx


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--url', default='http://127.0.0.1:8000')
    args = p.parse_args()
    q = dict(borough='Manhattan', venue_types=['Restaurant'], cuisines=['Italian'],
             max_price_level=1, limit=5, ranking_method='B2')
    with httpx.Client(base_url=args.url, timeout=60) as c:
        r = c.post('/rank', json=q)
        r.raise_for_status()
        body = r.json()
        result = body['result']
        assert result['total_candidates'] == 13 and result['returned'] == 5
        assert [v['name'] for v in result['ranked']] == ['Pisillo', 'Non Solo Piada', 'II Corallo Trattoria', 'Farina', 'San Marzano']
        assert all(v['price_level'] == 1 for v in result['ranked'])
        assert r.headers['X-Request-ID']
        print('B2 control: PASS; model version:', body['model_version'])
        r = c.post('/rank', json={**q, 'ranking_method': 'B1'})
        r.raise_for_status()
        result = r.json()['result']
        assert result['ranking_method'] == 'B1' and result['returned'] == 5
        counts = [v['num_of_reviews'] for v in result['ranked']]
        assert counts == sorted(counts, reverse=True)
        print('B1 control: PASS')
        assert c.post('/rank', json={**q, 'limit': 0}).status_code == 422
        print('Invalid input: PASS (422)')
    print('API smoke: PASS (3/3)')


if __name__ == '__main__':
    main()
