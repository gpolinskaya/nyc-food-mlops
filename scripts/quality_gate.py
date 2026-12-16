"""Regression release gate: evaluate one explicit MLflow run against the current checkout."""
import argparse
import json
import subprocess
from datetime import datetime, timezone

from run_logged_tests import ROOT, digest, git

MIN_TESTS = 276
SCOPE = 'evals/ tests/'
COUNTS = ('pytest_total', 'pytest_passed', 'pytest_failed', 'pytest_errors', 'pytest_skipped')


def evaluate(metrics, params, status, current, data_status):
    """Return failed checks; missing evidence is a failure, never a pass."""
    checks = {
        'run_finished': status == 'FINISHED',
        'live_regression_run': params.get('run_type') == 'live_tests' and params.get('test_scope') == SCOPE,
        'minimum_test_count': metrics.get('pytest_total', -1) >= MIN_TESTS,
        'all_tests_passed': metrics.get('pytest_pass_rate') == 1.0 and metrics.get('pytest_passed') == metrics.get('pytest_total') and all(k in metrics for k in COUNTS),
        'no_failed_tests': metrics.get('pytest_failed') == 0,
        'no_errors': metrics.get('pytest_errors') == 0,
        'no_skipped_tests': metrics.get('pytest_skipped') == 0,
        'pytest_exit_ok': metrics.get('pytest_exit_code') == 0,
        'tested_clean_checkout': params.get('git_dirty') == 'false',
        'current_clean_checkout': current.get('git_dirty') == 'false',
        'same_git_commit': bool(current.get('git_commit')) and params.get('git_commit') == current['git_commit'],
        'dvc_data_up_to_date': data_status == {},
    }
    for name in ('nyc_food', 'nyc_food_demo'):
        for suffix in ('_sha256', '_dvc_sha256'):
            key = name + suffix
            checks['same_' + key] = bool(current.get(key)) and params.get(key) == current[key]
    return checks


def current_state():
    state = {'git_commit': git('rev-parse', 'HEAD'),
             'git_dirty': str(bool(git('status', '--porcelain'))).lower()}
    for name in ('nyc_food', 'nyc_food_demo'):
        db = ROOT / 'data' / (name + '.duckdb')
        pointer = ROOT / 'data' / (name + '.duckdb.dvc')
        state[name + '_sha256'] = digest(db) if db.is_file() else None
        state[name + '_dvc_sha256'] = digest(pointer) if pointer.is_file() else None
    # The pipeline uses these two versioned datasets only. A failed DVC check raises an error.
    result = subprocess.run(['dvc', 'status', '--json', 'data/nyc_food.duckdb.dvc',
                             'data/nyc_food_demo.duckdb.dvc'], cwd=ROOT,
                            check=True, capture_output=True, text=True)
    return state, json.loads(result.stdout)


def main():
    import mlflow
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--tracking-uri', default='http://127.0.0.1:5000')
    args = parser.parse_args()
    try:
        mlflow.set_tracking_uri(args.tracking_uri)
        client = mlflow.MlflowClient()
        run = client.get_run(args.run_id)
        experiment = client.get_experiment(run.info.experiment_id)
        if experiment.name != 'NYC Food Agent' or run.info.lifecycle_stage != 'active':
            raise ValueError('Run must be active and belong to NYC Food Agent')
        current, data_status = current_state()
        checks = evaluate(run.data.metrics, run.data.params, run.info.status, current, data_status)
        passed = all(checks.values())
        decision = 'PASS' if passed else 'BLOCK'
        report = {'gate': 'software_regression_v1', 'decision': decision,
                  'checked_at_utc': datetime.now(timezone.utc).isoformat(),
                  'run_id': args.run_id, 'minimum_tests': MIN_TESTS,
                  'current': current, 'dvc_status': data_status, 'checks': checks}
        # Evidence is separate from the original test metrics. Each decision has its own artifact.
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        client.log_dict(args.run_id, report, 'quality_gate/' + stamp + '.json')
        client.set_tag(args.run_id, 'software_quality_gate', decision)
        for name, ok in checks.items():
            print(('PASS' if ok else 'FAIL') + '  ' + name)
        print('Quality Gate:', decision)
        return 0 if passed else 1
    except Exception as exc:
        print('Quality Gate: ERROR (release blocked):', type(exc).__name__, str(exc))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
