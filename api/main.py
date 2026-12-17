"""Read-only ranking API for the approved MLflow model."""
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from threading import Lock
from typing import Literal
from uuid import uuid4

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger('uvicorn.error')
MODEL_NAME = 'NYC Food Ranker'


class RankRequest(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    borough: str | None = Field(default=None, min_length=1, max_length=100)
    venue_types: list[str] | None = Field(default=None, min_length=1, max_length=20)
    max_price_level: int | None = Field(default=None, ge=1, le=4)
    min_rating: float | None = Field(default=None, ge=1, le=5)
    dohmh_reliable_only: bool = False
    name_contains: str | None = Field(default=None, min_length=1, max_length=200)
    min_reviews: int | None = Field(default=None, ge=0, le=2147483647)
    limit: int = Field(default=10, ge=1, le=20)
    cuisines: list[str] | None = Field(default=None, min_length=1, max_length=20)
    ranking_method: Literal['B1', 'B2'] = 'B2'


_portable_dir = None


def _portable_path(local):
    """Keep the mounted MLflow model read-only and reuse its artifact files."""
    global _portable_dir
    from pathlib import Path, PureWindowsPath
    from tempfile import TemporaryDirectory
    import yaml

    root = Path(local).resolve()
    if os.name != 'posix' or not (root / 'MLmodel').is_file():
        return local
    config = yaml.safe_load((root / 'MLmodel').read_text(encoding='utf-8'))
    flavor = config['flavors']['python_function']
    code = flavor.get('model_code_path')
    if not code or not PureWindowsPath(code).drive:
        return local
    filename = PureWindowsPath(code).name
    if filename != 'ranker_model.py' or not (root / filename).is_file():
        raise FileNotFoundError('Expected packaged ranker_model.py')
    _portable_dir = TemporaryDirectory(prefix='nyc-model-')
    stage = Path(_portable_dir.name)
    for item in root.iterdir():
        if item.name not in ('MLmodel', '__pycache__'):
            (stage / item.name).symlink_to(item)
    flavor['model_code_path'] = filename
    (stage / 'MLmodel').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    return str(stage)


def load_ranker():
    import mlflow
    # Optional local, explicitly versioned package for offline container deployment.
    local = os.getenv('RANKER_MODEL_PATH')
    if local:
        version = os.environ['RANKER_MODEL_VERSION']
        if not version.isdigit() or int(version) < 1:
            raise ValueError('A positive registered model version is required')
        return mlflow.pyfunc.load_model(_portable_path(local)), version
    mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI', 'http://127.0.0.1:5000'))
    version = mlflow.MlflowClient().get_model_version_by_alias(MODEL_NAME, 'champion')
    if version.status != 'READY':
        raise RuntimeError('Champion is not ready')
    return mlflow.pyfunc.load_model(f'models:/{MODEL_NAME}/{version.version}'), str(version.version)


def create_app(loader=load_ranker):
    @asynccontextmanager
    async def lifespan(app):
        app.state.model, app.state.version = loader()
        app.state.lock = Lock()
        logger.info('ranker_ready model_version=%s', app.state.version)
        yield

    app = FastAPI(title='NYC Food Ranker', lifespan=lifespan)

    @app.middleware('http')
    async def log_request(request: Request, call_next):
        request_id = uuid4().hex
        started = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers['X-Request-ID'] = request_id
            return response
        finally:
            if request.url.path in ('/rank', '/predict', '/health', '/version'):
                logger.info('rank_request %s', json.dumps({
                    'request_id': request_id, 'path': request.url.path,
                    'model_version': getattr(app.state, 'version', None),
                    'status_code': status,
                    'latency_ms': round((time.perf_counter() - started) * 1000, 2),
                }))

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        # Do not echo arbitrary input or log request bodies.
        return JSONResponse(status_code=422, content={'detail': 'Invalid ranking parameters'})

    @app.get('/health')
    def health():
        return {'status': 'ok', 'model_version': app.state.version}

    @app.get('/version')
    def version():
        return {'model_name': MODEL_NAME, 'model_version': app.state.version}

    class Prediction(BaseModel):
        model_version: str
        result: dict

    @app.post('/predict', response_model=Prediction)
    @app.post('/rank', include_in_schema=False)
    def rank(query: RankRequest):
        if not any(getattr(query, k) is not None for k in query.model_fields_set):
            raise HTTPException(422, 'Provide at least one ranking parameter')
        frame = pd.DataFrame({'request_json': [query.model_dump_json()]})
        try:
            with app.state.lock:
                result = json.loads(app.state.model.predict(frame).iloc[0]['result_json'])
            if not isinstance(result, dict):
                raise ValueError('Invalid model response')
        except Exception as exc:
            logger.error('rank_inference_error model_version=%s error_type=%s',
                         app.state.version, type(exc).__name__)
            raise HTTPException(503, 'Ranking model unavailable') from None
        if 'error' in result:
            raise HTTPException(422, 'Invalid ranking parameters')
        if not {'ranked', 'returned', 'total_candidates'} <= result.keys():
            raise HTTPException(503, 'Invalid model response')
        return {'model_version': app.state.version, 'result': result}

    return app


app = create_app()
