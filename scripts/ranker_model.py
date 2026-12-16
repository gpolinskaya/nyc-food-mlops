"""MLflow model from code: isolated, read-only B1/B2 inference."""
import hashlib
import importlib
import importlib.util
import json
import sys
from pathlib import Path
from uuid import uuid4

import mlflow
import pandas as pd


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


class Ranker(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        source = Path(context.artifacts['source'])
        db = Path(context.artifacts['database'])
        manifest = json.loads((source / 'manifest.json').read_text(encoding='utf-8'))
        if sha256(db) != manifest['database_sha256']:
            raise ValueError('Packaged database checksum mismatch')
        for filename, expected in manifest['source_sha256'].items():
            if sha256(source / filename) != expected:
                raise ValueError('Packaged source checksum mismatch: ' + filename)
        # Separate namespace for each loaded model, including models with identical code.
        name = '_nyc_ranker_' + uuid4().hex
        spec = importlib.util.spec_from_file_location(name, source / '__init__.py',
                                                     submodule_search_locations=[str(source)])
        package = importlib.util.module_from_spec(spec)
        sys.modules[name] = package
        spec.loader.exec_module(package)
        database = importlib.import_module(name + '.database')
        database.DB_MODE = 'real'
        database.DB_PATH = db
        self._rank = importlib.import_module(name + '.tools').rank_best_venues

    def predict(self, context, model_input):
        if not isinstance(model_input, pd.DataFrame) or list(model_input.columns) != ['request_json']:
            raise ValueError('Expected one string column: request_json')
        results = []
        allowed = {'borough', 'venue_types', 'max_price_level', 'min_rating',
                   'dohmh_reliable_only', 'name_contains', 'min_reviews', 'limit',
                   'cuisines', 'ranking_method'}
        for raw in model_input['request_json']:
            request = json.loads(raw)
            if not isinstance(request, dict) or not set(request) <= allowed:
                raise ValueError('Unknown or invalid ranking parameters')
            result = self._rank(**request)
            results.append(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return pd.DataFrame({'result_json': results})


mlflow.models.set_model(Ranker())
