"""Replay recorded Airflow checks offline. This does not run model inference."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'artifacts/airflow.json'
FILES = ['pipeline/ranker.jsonl', 'pipeline/run_airflow.py', 'dags/nyc_release.py',
         'api/main.py', 'Dockerfile', 'requirements-api.txt']


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def hashes():
    return {p: hashlib.sha256((ROOT/p).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
            for p in FILES}


def export():
    paths = list((ROOT/'outputs/airflow').glob('*/summary.json'))
    require(paths, 'No summary. Run pipeline/run_airflow.py first')
    summary = max(paths, key=lambda p: p.stat().st_mtime_ns)
    info = json.loads(summary.with_name('input.json').read_text(encoding='utf8'))
    require(info['dirty'] is False, 'Airflow ran with uncommitted files. Rerun on a clean checkout')
    for name in FILES[1:3]:
        path = ROOT/name
        require(hashlib.sha256(path.read_bytes()).hexdigest() == info['code_sha256'][path.name],
                'Pipeline changed since evaluation')
    report = json.loads(summary.read_text(encoding='utf8'))
    report['source'] = info
    report['files'] = hashes()
    for run in report['runs']:
        folder = summary.parent/run['run_id'].replace(':','_').replace('+','_').replace('/','_')
        run['rows'] = json.loads((folder/'evaluate.json').read_text(encoding='utf8'))
        require((folder/'release.json').exists() == run['published'], 'Release file mismatch')
    return report


def score(cases, rows):
    require(len(rows) == len(cases) == 10, 'Expected ten cases')
    total = 0
    for c, r in zip(cases, rows):
        expected = c.get('ids', c['expected'])
        require(c['id'] == r['id'] and expected == r['expected'], 'Invalid case or reference')
        status = 422 if expected == 422 else 200
        ok = bool(r['request_id']) and r['status'] == status and r['actual'] == expected
        require(ok == r['ok'], 'Inconsistent case verdict')
        total += int(ok)
    return total


def approved(points):
    return points == 10


def verify(report):
    info = report['source']
    require(report['files'] == hashes() and info['eval_sha256'] == hashes()[FILES[0]],
            'Inputs changed. Refresh Airflow evidence')
    require(info['dirty'] is False, 'Uncommitted pipeline')
    cases = info['cases']
    local = [json.loads(s) for s in (ROOT/FILES[0]).read_text(encoding='utf8').splitlines()]
    require([{k:v for k,v in c.items() if k!='ids'} for c in cases] == local, 'Eval mismatch')
    require([r['candidate'] for r in report['runs']] == ['B2','B1','B2'], 'Missing runs')
    for run in report['runs']:
        method = run['candidate']
        scores = {m:score(cases,run['rows'][m]) for m in ('B1','B2')}
        passed = approved(scores[method])
        print(method, scores[method], '/ 10', 'PASS' if passed else 'BLOCK')
        require(scores == run['scores'] and run['required'] == 10, 'Score mismatch')
        require(passed == (method == 'B2') == run['published'] == run['passed'], 'Bad release')
        require(run['states'] == dict(prepare='success',evaluate='success',
                validate='success' if passed else 'failed',
                publish='success' if passed else 'upstream_failed'), 'Bad DAG states')


if __name__ == '__main__':
    generate = sys.argv[1:] == ['--export']
    report = export() if generate else json.loads(REPORT.read_text(encoding='utf8'))
    verify(report)
    if generate:
        REPORT.parent.mkdir(exist_ok=True)
        REPORT.write_text(json.dumps(report, indent=2)+'\n', encoding='utf8')
    print('CI quality gate: PASS')
