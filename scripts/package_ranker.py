"""Package committed B1/B2 code and versioned research data; verify parity locally."""
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from quality_gate import current_state

FILES = ('__init__.py', 'database.py', 'tools.py', 'booking.py', 'schemas.py',
         'cuisine_config.py', 'ranking_config.py')
CONTROL = dict(borough='Manhattan', venue_types=['Restaurant'], cuisines=['Italian'],
               max_price_level=1, limit=5, ranking_method='B2')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    import mlflow
    import pandas as pd
    from mlflow.models import ModelSignature
    from mlflow.types import Schema, ColSpec
    current, dvc = current_state()
    if current['git_dirty'] != 'false' or dvc != {}:
        raise RuntimeError('Clean Git checkout and up-to-date DVC data required')
    os.environ['DB_MODE'] = 'real'
    from src.tools import rank_best_venues
    from src.database import close_connection
    db = ROOT / 'data' / 'nyc_food.duckdb'
    queries = [CONTROL, {**CONTROL, 'ranking_method': 'B1'},
               {**CONTROL, 'limit': 1}, {**CONTROL, 'name_contains': 'zzzz_no_match_zzzz'},
               {**CONTROL, 'limit': 0}]
    try:
        expected = [rank_best_venues(**q) for q in queries]
    finally:
        close_connection()
    first = expected[0]
    assert first['total_candidates'] == 13 and first['returned'] == 5
    assert [v['name'] for v in first['ranked']] == ['Pisillo', 'Non Solo Piada', 'II Corallo Trattoria', 'Farina', 'San Marzano']
    assert all(v['price_level'] == 1 for v in first['ranked'])
    assert expected[3]['returned'] == 0 and 'error' in expected[4]
    frame = pd.DataFrame({'request_json': [json.dumps(q) for q in queries]})
    signature = ModelSignature(Schema([ColSpec('string', 'request_json')]),
                               Schema([ColSpec('string', 'result_json')]))
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output = ROOT / 'outputs' / ('ranker_' + stamp)
    output.mkdir(parents=True)
    model_path = output / 'model'
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / 'ranker_source'
        source.mkdir()
        for filename in FILES:
            blob = subprocess.check_output(['git', 'show', current['git_commit'] + ':src/' + filename], cwd=ROOT)
            (source / filename).write_bytes(blob)
        manifest = {'git_commit': current['git_commit'], 'database_sha256': current['nyc_food_sha256'],
                    'dvc_pointer_sha256': current['nyc_food_dvc_sha256'],
                    'source_sha256': {f: sha256(source / f) for f in FILES},
                    'model_scope': 'historical read-only B1/B2'}
        (source / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        requirements = [name + '==' + md.version(name) for name in
                        ('mlflow', 'duckdb', 'pandas', 'pyarrow', 'python-dotenv',
                         'pydantic', 'pydantic-ai-slim', 'openpyxl', 'tzdata')]
        mlflow.pyfunc.save_model(path=str(model_path), python_model=str(ROOT / 'scripts' / 'ranker_model.py'),
                                artifacts={'database': str(db), 'source': str(source)},
                                signature=signature, input_example=frame.iloc[:1],
                                pip_requirements=requirements, metadata=manifest)
    loaded = mlflow.pyfunc.load_model(str(model_path))
    actual = [json.loads(s) for s in loaded.predict(frame)['result_json']]
    if actual != expected:
        raise RuntimeError('Packaged model differs from direct ranking')
    after, after_dvc = current_state()
    if after != current or after_dvc != {}:
        raise RuntimeError('Code or datasets changed during packaging')
    report = {'status': 'PASS', 'checks_passed': len(queries), 'manifest': manifest,
              'control_result': first, 'model_path': str(model_path)}
    (output / 'package_check.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Package parity: PASS (5/5)')
    print('Model path:', model_path)
    print('Report:', output / 'package_check.json')


if __name__ == '__main__':
    main()
