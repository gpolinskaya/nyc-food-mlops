FROM nyc-food-api:v1
COPY monitored.py /app/monitored.py
CMD ["python","-m","uvicorn","monitored:app","--host","0.0.0.0","--port","8000","--no-access-log"]
