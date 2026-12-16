"""Run local regression tests and record actual results in MLflow."""
import argparse
import hashlib
import json
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_junit(path):
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == 'testsuite' else root.findall('testsuite')
    if not suites or any('tests' not in s.attrib for s in suites):
        raise ValueError('JUnit XML contains no test suite counters')
    counts = {k: sum(int(s.get(k, '0')) for s in suites)
              for k in ('tests', 'failures', 'errors', 'skipped')}
    total = counts['tests']
    passed = total - counts['failures'] - counts['errors'] - counts['skipped']
    if passed < 0 or any(v < 0 for v in counts.values()):
        raise ValueError('Invalid JUnit test counters')
    return {'pytest_total': total, 'pytest_passed': passed,
            'pytest_failed': counts['failures'], 'pytest_errors': counts['errors'],
            'pytest_skipped': counts['skipped'],
            'pytest_pass_rate': passed / total if total else 0.0}


def main():
    import mlflow
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tracking-uri', default='http://127.0.0.1:5000')
    args = parser.parse_args()
    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment('NYC Food Agent')
    params = {'run_type': 'live_tests', 'test_scope': 'evals/ tests/',
              'git_commit': git('rev-parse', 'HEAD'),
              'git_dirty': str(bool(git('status', '--porcelain'))).lower(),
              'python_version': sys.version.split()[0],
              'mlflow_version': mlflow.__version__}
    # Record actual data fingerprints, not just the reference tag.
    for name in ('nyc_food', 'nyc_food_demo'):
        db = ROOT / 'data' / (name + '.duckdb')
        pointer = ROOT / 'data' / (name + '.duckdb.dvc')
        params[name + '_sha256'] = digest(db)
        params[name + '_dvc_sha256'] = digest(pointer)
    output = ROOT / 'outputs'
    output.mkdir(exist_ok=True)
    run = mlflow.start_run(run_name='Live regression tests')
    run_id = run.info.run_id
    xml = output / ('pytest_' + run_id + '.xml')
    status = 'FAILED'
    try:
        mlflow.log_params(params)
        started = time.perf_counter()
        result = subprocess.run([sys.executable, '-m', 'pytest', 'evals/', 'tests/',
                                 '-q', '--junitxml=' + str(xml)], cwd=ROOT)
        elapsed = time.perf_counter() - started
        metrics = {'pytest_duration_sec': elapsed, 'pytest_exit_code': result.returncode}
        mlflow.log_metrics(metrics)
        if not xml.is_file():
            raise RuntimeError('pytest did not generate JUnit XML')
        counts = read_junit(xml)
        mlflow.log_metrics(counts)
        # Keep raw XML local; register only aggregate results in MLflow.
        mlflow.log_dict({'params': params, 'metrics': {**metrics, **counts},
                         'xml_sha256': digest(xml)}, 'test_summary.json')
        print('Run ID:', run_id)
        print('JUnit XML:', xml)
        print('Metrics:', json.dumps({**metrics, **counts}))
        status = 'FINISHED' if result.returncode == 0 else 'FAILED'
        return result.returncode
    finally:
        mlflow.end_run(status=status)


if __name__ == '__main__':
    raise SystemExit(main())
