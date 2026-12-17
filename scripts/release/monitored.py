"""Service v2: expose inference timing without logging request bodies."""
import json
import time
from api.main import create_app, load_ranker


def monitored_loader():
    model, version = load_ranker()

    class Timed:
        def predict(self, frame):
            start = time.perf_counter()
            result = model.predict(frame)
            elapsed = (time.perf_counter() - start) * 1000
            result.attrs['inference_ms'] = round(elapsed, 3)
            body = json.loads(result.iloc[0]['result_json'])
            if 'error' not in body:
                body['inference_ms'] = result.attrs['inference_ms']
                result.iat[0, result.columns.get_loc('result_json')] = json.dumps(body)
            return result

    return Timed(), version


app = create_app(monitored_loader)


@app.middleware('http')
async def service_version(request, call_next):
    response = await call_next(request)
    response.headers['X-Service-Version'] = 'v2'
    return response
