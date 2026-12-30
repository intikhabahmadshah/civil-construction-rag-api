@echo off
setlocal
title Civil Construction PM RAG API - Tests

set "BACKEND=%~dp0backend"
set "VENV_PY=%BACKEND%\venv\Scripts\python.exe"

echo ============================================================
echo   Running Automated pytest Suite (Offline / No API Key)
echo ============================================================
echo.

cd /d "%BACKEND%" || (
    echo [ERROR] Could not find backend folder: "%BACKEND%"
    pause
    exit /b 1
)

if not exist "%VENV_PY%" (
    echo [SETUP] Creating Python virtual environment...
    python -m venv --system-site-packages venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
    "%VENV_PY%" -m pip install -r requirements-dev.txt
    if errorlevel 1 (
        echo [ERROR] Failed to install dependencies.
        pause
        exit /b 1
    )
)

"%VENV_PY%" -c "import pytest" >nul 2>&1
if errorlevel 1 (
    echo [SETUP] Installing pytest...
    "%VENV_PY%" -m pip install pytest
)

"%VENV_PY%" -m pytest -v
set "RC=%ERRORLEVEL%"

echo.
if "%RC%"=="0" (
    echo [PASS] All tests passed!
) else (
    echo [FAIL] Some tests failed. Exit code: %RC%
)
echo.
if not "%NO_PAUSE%"=="1" pause
exit /b %RC%
