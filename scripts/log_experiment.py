"""Import original NYC Food Agent Eval results into local MLflow (read-only sources)."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

DEFAULT_SOURCE = Path(r'C:\GP_Projects\nyc-food-agent')
TRACKING_URI = 'http://127.0.0.1:5000'
EXPERIMENT = 'NYC Food Agent'
GUARD_PREFIX = 'real_guard_interventions_'
GUARD_SOURCE = 'historical results.json'
GUARD_FIELDS = ('duplicate_calls_dropped', 'invalid_calls_dropped',
                'repeated_calls_blocked', 'filter_drop_warnings',
                'recovery_used', 'contract_retries', 'side_effects_blocked')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def numeric(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def flatten_metrics(obj, prefix, target):
    for key, value in obj.items():
        name = f'{prefix}_{key}' if prefix else key
        if numeric(value):
            target[name] = value
        elif isinstance(value, dict):
            flatten_metrics(value, name, target)


def record_params(records, params):
    for key in ('model', 'prompt_version', 'db_mode', 'max_output_tokens'):
        values = {str(r[key]) for r in records if r.get(key) is not None}
        if len(values) == 1:
            params[key] = next(iter(values))
        elif len(values) > 1:
            params[key] = 'mixed: ' + ', '.join(sorted(values))


def performance(records, metrics):
    metrics['turns_recorded'] = len(records)
    for field in ('latency_sec', 'input_tokens', 'output_tokens', 'llm_requests', 'tool_calls'):
        values = [r.get(field) for r in records if numeric(r.get(field))]
        if values:
            metrics[f'{field}_observations'] = len(values)
            metrics[f'{field}_mean_per_turn'] = mean(values)
            metrics[f'{field}_sum'] = sum(values)


def recover_guard_metrics(turns):
    """Aggregate only fields present and valid in every recorded turn."""
    if not turns:
        return {}
    guards = []
    for turn in turns:
        record = turn.get('record')
        guard = record.get('guard') if isinstance(record, dict) else None
        if not isinstance(guard, dict):
            return {}
        guards.append(guard)
    metrics = {}
    for field in GUARD_FIELDS:
        values = [g.get(field) for g in guards]
        if field == 'recovery_used':
            valid = all(type(v) is bool for v in values)
            counts = values
        elif field in ('contract_retries', 'side_effects_blocked'):
            valid = all(isinstance(v, list) for v in values)
            counts = [len(v) for v in values] if valid else []
        else:
            valid = all(type(v) is int and v >= 0 for v in values)
            counts = values
        if valid:
            metrics[GUARD_PREFIX + field] = sum(counts)
    return metrics


def backfill_guard_metrics(client, run, metrics):
    """Never overwrite existing metric values or add duplicate metric events."""
    for key, value in metrics.items():
        if key in run.data.metrics and run.data.metrics[key] != value:
            raise RuntimeError(f'Conflicting guard metric: {run.info.run_id} {key}')
    missing = {k: v for k, v in metrics.items() if k not in run.data.metrics}
    for key, value in missing.items():
        client.log_metric(run.info.run_id, key, value)
    if metrics and run.data.tags.get('guard_metrics_source') != GUARD_SOURCE:
        client.set_tag(run.info.run_id, 'guard_metrics_source', GUARD_SOURCE)
    return len(missing)


def source_hash(files):
    h = hashlib.sha256()
    for path in files:
        h.update(path.name.encode('utf-8'))
        h.update(path.read_bytes())
    return h.hexdigest()


def collect(folder, suite):
    params = {'run_type': 'historical', 'eval_suite': suite,
              'source_run_id': folder.name, 'source_date': folder.name[:8],
              'import_schema_version': '1'}
    metrics = {}
    files = []
    recovered = {}
    if suite == 'demo':
        path = folder / 'results.json'
        rows = read(path)
        if not isinstance(rows, list) or not rows:
            raise ValueError(f'Invalid demo results: {path}')
        files.append(path)
        params['eval_method_version'] = 'not_recorded'
        params['distinct_cases'] = len({r['case'] for r in rows})
        params['repeats_observed'] = len({r['repeat'] for r in rows})
        params['scope'] = 'full_suite' if params['distinct_cases'] == 13 else 'subset'
        metrics['demo_total'] = len(rows)
        metrics['demo_passed'] = sum(r['passed'] is True for r in rows)
        metrics['demo_pass_rate'] = metrics['demo_passed'] / len(rows)
        if all(isinstance(r.get('strict_passed'), bool) for r in rows):
            metrics['demo_strict_passed'] = sum(r['strict_passed'] for r in rows)
            metrics['demo_strict_pass_rate'] = metrics['demo_strict_passed'] / len(rows)
        turns = [t for r in rows for t in r.get('turns', [])]
        records = [t['record'] for t in turns if isinstance(t.get('record'), dict)]
        record_params(records, params)
        performance(records, metrics)
        for field in ('generated_tool_calls', 'retained_tool_calls', 'successful_tool_returns'):
            vals = [t.get(field) for t in turns if numeric(t.get(field))]
            if vals:
                metrics[field + '_sum'] = sum(vals)
                metrics[field + '_observations'] = len(vals)
    else:
        path = folder / 'summary.json'
        payload = read(path)
        files.append(path)
        meta = payload['meta']
        for key in ('db_mode', 'started', 'finished', 'cases_selected', 'repeat', 'isolation_ok'):
            if key in meta:
                params[key] = meta[key]
        params['eval_method_version'] = meta.get('eval_method_version', 'not_recorded')
        for key, value in meta.get('model_params', {}).items():
            if isinstance(value, (str, int, float, bool)):
                params['ranking_' + key] = value
        summary = payload.get('summary')
        if summary is None:
            params['eval_suite'] = 'oracle'
            params['scope'] = 'oracle_only'
            checks = payload['oracle_check']
            valid = [r for r in checks if isinstance(r.get('tool_agrees_with_oracle'), bool)]
            metrics['oracle_checks_total'] = len(checks)
            metrics['oracle_checks_evaluated'] = len(valid)
            metrics['oracle_checks_passed'] = sum(r['tool_agrees_with_oracle'] for r in valid)
            if valid:
                metrics['oracle_pass_rate'] = metrics['oracle_checks_passed'] / len(valid)
        else:
            params['scope'] = 'full_suite' if meta.get('cases_selected') == 40 else 'subset'
            flatten_metrics(summary, 'real', metrics)
            path = folder / 'results.json'
            if path.is_file():
                files.append(path)
                rows = read(path)['results']
                turns = [t for r in rows if not r.get('skip') for t in r.get('turns', [])]
                records = [t['record'] for r in rows for t in r.get('turns', []) if isinstance(t.get('record'), dict)]
                record_params(records, params)
                performance(records, metrics)
                recovered = {k: v for k, v in recover_guard_metrics(turns).items() if k not in metrics}
                metrics.update(recovered)
            # The final baseline identity is documented in the project archive.
            if folder.name == '20261207_135225_653db0':
                params['agent_version'] = 'V2.6.1'
    params['source_sha256'] = source_hash(files)
    return params, metrics, recovered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    plans = []
    for suite, relative in [('demo', 'evals/results'), ('real', 'evals/results_real')]:
        root = args.source / relative
        if not root.is_dir():
            raise SystemExit(f'Missing source directory: {root}')
        for folder in sorted(root.iterdir()):
            if folder.is_dir() and (folder / ('results.json' if suite == 'demo' else 'summary.json')).is_file():
                plans.append(collect(folder, suite))
    print('Source runs found:', len(plans))
    for params, metrics, recovered in plans:
        suite = params['eval_suite']
        score = metrics.get('demo_pass_rate') if suite == 'demo' else metrics.get('oracle_pass_rate') if suite == 'oracle' else metrics.get('real_task_quality_share', metrics.get('real_pass_rate_share'))
        label = 'demo pass' if suite == 'demo' else 'oracle agreement' if suite == 'oracle' else 'task quality' if 'real_task_quality_share' in metrics else 'legacy pass'
        print(f"{suite:6} {params['source_run_id']} {params.get('prompt_version', '-'):5} {params['scope']:11} {label}: {score:.2%}" if score is not None else str(params['source_run_id']))
        if recovered:
            print('  Guard metrics recovered:', {k.removeprefix(GUARD_PREFIX): v for k, v in recovered.items()})
    if args.dry_run:
        print('Dry run: no MLflow runs created.')
        return
    import mlflow
    mlflow.set_tracking_uri(TRACKING_URI)
    experiment = mlflow.set_experiment(EXPERIMENT)
    client = mlflow.MlflowClient()
    created = skipped = updated = added = 0
    for params, metrics, recovered in plans:
        key = params['eval_suite'] + ':' + params['source_run_id']
        existing = client.search_runs([experiment.experiment_id], filter_string=f"tags.import_key = '{key}'")
        if existing:
            if len(existing) != 1 or existing[0].info.status != 'FINISHED' or existing[0].data.params.get('source_sha256') != params['source_sha256']:
                raise RuntimeError(f'Conflicting or incomplete import: {key}; inspect in MLflow before retrying.')
            count = backfill_guard_metrics(client, existing[0], recovered) if recovered else 0
            if count:
                updated += 1
                added += count
                print('Guard metrics added:', key, count)
            skipped += 1
            continue
        with mlflow.start_run(run_name=f"{params['eval_suite'].upper()} {params['source_run_id']}") as run:
            mlflow.set_tag('import_key', key)
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            if recovered:
                mlflow.set_tag('guard_metrics_source', GUARD_SOURCE)
            mlflow.log_dict({'params': params, 'metrics': metrics}, 'imported_summary.json')
            print('Imported:', key, run.info.run_id)
        created += 1
    print(f'Import complete: {created} created, {skipped} already imported.')
    print(f'Guard backfill: {updated} runs updated, {added} metrics added.')


if __name__ == '__main__':
    main()
