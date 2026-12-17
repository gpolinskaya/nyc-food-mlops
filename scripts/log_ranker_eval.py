"""Re-score saved Airflow responses and log paired evaluations. No new inference."""
import hashlib
import json
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'pipeline'))
import ci_gate

MODEL = 'NYC Food Ranker'
PACK = '3d62966371d74e9bb771e23004ddeee6'
EXPERIMENT = 'NYC Food Agent'
OUTPUT = ROOT / 'artifacts' / 'mlflow_comparison.json'


def prepare():
    report = json.loads(ci_gate.REPORT.read_text(encoding='utf-8'))
    ci_gate.verify(report)
    source = report['source']
    normalized = json.dumps(report, sort_keys=True).encode()
    digest = hashlib.sha256(normalized).hexdigest()
    result = []
    for method, role in [('B1','baseline'), ('B2','candidate')]:
        run = next(x for x in report['runs'] if x['candidate'] == method)
        rows = run['rows'][method]
        points = ci_gate.score(source['cases'], rows)
        valid = [r for r in rows if r['expected'] != 422]
        invalid = [r for r in rows if r['expected'] == 422]
        record = dict(method=method, role=role, airflow_run=run['run_id'],
                      decision='PASS' if ci_gate.approved(points) else 'BLOCK',
                      metrics=dict(case_pass_rate=points/len(rows), passed_cases=points,
                                   total_cases=len(rows), exact_lists=sum(r['ok'] for r in valid),
                                   rejected_invalid=sum(r['ok'] for r in invalid),
                                   mean_valid_api_ms=round(statistics.mean(r['latency_ms'] for r in valid),3)))
        result.append((record,rows))
    return source, digest, result


def main():
    os.chdir(ROOT)
    source, digest, pairs = prepare()
    if not (ROOT/'mlflow.db').is_file():
        raise SystemExit('Missing original mlflow.db. Run in the original project folder.')
    import mlflow
    from mlflow import MlflowClient
    mlflow.set_tracking_uri('sqlite:///mlflow.db')
    client = MlflowClient()
    model = client.get_model_version(MODEL, '1')
    exp = client.get_experiment_by_name(EXPERIMENT)
    if not exp or model.run_id != PACK or str(source['model_version']) != '1':
        raise SystemExit('Unexpected model registry or experiment.')
    if client.get_run(PACK).data.params.get('database_sha256') != source['database']:
        raise SystemExit('Database checksum mismatch.')
    records = []
    for item, rows in pairs:
        method = item['method']
        key = digest + '-' + method
        matches = client.search_runs([exp.experiment_id],
            filter_string=f"tags.replay_key = '{key}' AND attributes.status = 'FINISHED'")
        if matches:
            rid = matches[0].info.run_id
        else:
            tags = dict(replay_key=key, role=item['role'], source_type='Airflow saved responses',
                        git_commit=source['commit'],eval_sha256=source['eval_sha256'],
                        release_decision=item['decision'], packaging_run_id=PACK,
                        airflow_run=item['airflow_run'])
            with mlflow.start_run(experiment_id=exp.experiment_id,
                    run_name='Ranker '+method+' '+item['role']+' - Airflow replay',tags=tags) as run:
                rid = run.info.run_id
                mlflow.log_params(dict(ranking_method=method, model_name=MODEL, model_version='1',
                    database_sha256=source['database'], image=source['api_image'],
                    eval_file='pipeline/ranker.jsonl', required_cases=10,
                    order_by='num_of_reviews' if method=='B1' else 'rating_adjusted',
                    smoothing_m='not_applicable' if method=='B1' else '10.2631',
                    replay_python=sys.version.split()[0], replay_mlflow=mlflow.__version__,
                    command='python scripts/log_ranker_eval.py'))
                mlflow.log_metrics(item['metrics'])
                mlflow.log_dict(dict(summary=item, cases=source['cases'], responses=rows),
                                'evaluation.json')
                mlflow.log_artifact(str(ROOT/'requirements-api.txt'))
        stored = client.get_run(rid)
        ci_gate.require(stored.info.status=='FINISHED' and
            all(stored.data.metrics.get(k)==v for k,v in item['metrics'].items()),
            'MLflow metric verification failed')
        ci_gate.require('evaluation.json' in {x.path for x in client.list_artifacts(rid)},
                        'Evaluation artifact not found')
        records.append(dict(item,run_id=rid))
        print(method, item['decision'], 'MLflow run ID:',rid)
    summary = dict(experiment=EXPERIMENT, source='Re-scored Airflow responses, no new inference',
                   model=MODEL,model_version='1',packaging_run=PACK,eval_commit=source['commit'],
                   eval_sha256=source['eval_sha256'],database_sha256=source['database'],runs=records)
    OUTPUT.write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
    print('MLflow comparison: PASS')
    print('Saved:',OUTPUT)


if __name__=='__main__':
    main()
