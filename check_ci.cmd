@echo off
setlocal
cd /d "%~dp0"
.venv\Scripts\python.exe pipeline\ci_gate.py --export || exit /b 1
.venv\Scripts\python.exe -m pytest -q tests\test_ranker_api.py tests\test_ci_gate.py || exit /b 1
.venv\Scripts\python.exe pipeline\ci_gate.py || exit /b 1
git remote
git status --short
