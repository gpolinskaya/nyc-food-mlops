FROM python:3.12-slim
WORKDIR /app
COPY requirements-api.txt .
RUN python -m pip install --no-cache-dir -r requirements-api.txt
COPY api/ api/
ENV RANKER_MODEL_PATH=/model PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["python","-m","uvicorn","api.main:app","--host","0.0.0.0","--port","8000","--no-access-log"]
