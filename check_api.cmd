@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
set "MODEL=%CD%\mlartifacts\1\3d62966371d74e9bb771e23004ddeee6\artifacts\ranker"
if not exist "%PY%" (echo Missing %PY% - check project folder & exit /b 1)
if not exist "%MODEL%\MLmodel" (echo Missing model: %MODEL% & exit /b 1)
docker version --format "{{.Server.Os}}" || exit /b 1
"%PY%" -m pytest -q tests\test_ranker_api.py || exit /b 1
docker build -t nyc-food-api:v1 . || exit /b 1
set "NAME=nyc-api-check-%RANDOM%"
docker run -d --name "%NAME%" -p 127.0.0.1:18000:8000 --mount "type=bind,source=%MODEL%,target=/model,readonly" -e RANKER_MODEL_VERSION=1 nyc-food-api:v1 || exit /b 1
for /L %%I in (1,1,60) do (
  curl.exe -fs --max-time 2 http://127.0.0.1:18000/health >nul && goto ready
  timeout /t 2 /nobreak >nul
)
echo Health check timed out
goto failed
:ready
"%PY%" scripts\smoke_api.py --url http://127.0.0.1:18000 || goto failed
docker logs "%NAME%"
docker rm -f "%NAME%" >nul
echo Docker API check: PASS
exit /b 0
:failed
docker logs "%NAME%"
docker rm -f "%NAME%" >nul
exit /b 1
