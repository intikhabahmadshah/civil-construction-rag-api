@echo off
setlocal
title Civil Construction PM RAG API - Launcher

set "ROOT=%~dp0"
set "BACKEND=%ROOT%backend"
set "FRONTEND=%ROOT%frontend\index.html"
set "VENV_PY=%BACKEND%\venv\Scripts\python.exe"
set "API_URL=http://127.0.0.1:8000"

echo ============================================================
echo   Civil Construction Project Management - RAG Assistant
echo ============================================================
echo.

cd /d "%BACKEND%" || (
    echo [ERROR] Could not find backend folder: "%BACKEND%"
    pause
    exit /b 1
)

:: 1. Ensure virtual environment exists
if not exist "%VENV_PY%" (
    echo [SETUP] Creating Python virtual environment...
    where python >nul 2>&1
    if errorlevel 1 (
        echo [ERROR] Python is not installed or not on PATH.
        pause
        exit /b 1
    )
    python -m venv --system-site-packages venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
    echo [SETUP] Installing dependencies from requirements-dev.txt...
    "%VENV_PY%" -m pip install -r requirements-dev.txt
    if errorlevel 1 (
        echo [ERROR] Failed to install dependencies.
        pause
        exit /b 1
    )
)

:: 2. Ensure required packages are available inside venv
"%VENV_PY%" -c "import fastapi, uvicorn, dotenv, multipart, httpx, pypdf, numpy" >nul 2>&1
if errorlevel 1 (
    echo [SETUP] Installing missing packages from requirements-dev.txt...
    "%VENV_PY%" -m pip install -r requirements-dev.txt
    if errorlevel 1 (
        echo [ERROR] Failed to install dependencies.
        pause
        exit /b 1
    )
)

:: 3. Check .env file and GROQ_API_KEY
if not exist "%BACKEND%\.env" (
    if exist "%BACKEND%\.env.example" (
        copy "%BACKEND%\.env.example" "%BACKEND%\.env" >nul
        echo [ACTION NEEDED] Created backend\.env from .env.example.
        echo Please replace "paste-your-groq-key-here" with your real GROQ_API_KEY.
        echo Opening backend\.env in Notepad...
        start "" notepad "%BACKEND%\.env"
        echo.
        echo Press any key AFTER saving your key to start the server...
        pause >nul
    ) else (
        echo [WARNING] backend\.env not found. Create it with GROQ_API_KEY=...
    )
) else (
    findstr /C:"paste-your-groq-key-here" "%BACKEND%\.env" >nul 2>&1
    if not errorlevel 1 (
        echo [WARNING] backend\.env still contains "paste-your-groq-key-here".
        echo Server will start, but /ask will fail until you add a real GROQ_API_KEY.
        echo.
    )
)

:: 4. Start backend API in a dedicated window if port 8000 is not already serving
powershell -NoProfile -Command "try { Invoke-RestMethod -Uri '%API_URL%/health' -TimeoutSec 2 | Out-Null; exit 0 } catch { exit 1 }" >nul 2>&1
if not errorlevel 1 goto ALREADY_RUNNING

echo [START] Starting FastAPI backend at %API_URL% ...
start "Civil Construction RAG API Server" /D "%BACKEND%" cmd /k ""%VENV_PY%" -m uvicorn main:app --reload --host 127.0.0.1 --port 8000"

echo [WAIT] Waiting for backend startup and document indexing...
powershell -NoProfile -Command "$ready = $false; for ($i = 0; $i -lt 30; $i++) { try { $h = Invoke-RestMethod -Uri '%API_URL%/health' -TimeoutSec 2; Write-Host ('[READY] Status: ' + $h.status + ' | Docs: ' + $h.documents + ' | Chunks: ' + $h.chunks + ' | API Key Set: ' + $h.api_key_set); $ready = $true; break } catch { Start-Sleep -Milliseconds 700 } }; if (-not $ready) { Write-Host '[WARNING] Server took too long to respond. Check the server window for errors.' }"
goto OPEN_BROWSER

:ALREADY_RUNNING
echo [INFO] Backend is already running at %API_URL%.

:OPEN_BROWSER

:: 5. Open Swagger docs and Frontend in default browser
echo.
echo [OPEN] Opening Swagger API docs and Frontend in your browser...
start "" "%API_URL%/docs"
start "" "%FRONTEND%"

echo.
echo ============================================================
echo   App launched!
echo   API Docs : %API_URL%/docs
echo   Health   : %API_URL%/health
echo   Frontend : %FRONTEND%
echo.
echo   To stop the server: close the "Civil Construction RAG API Server"
echo   window or press Ctrl+C inside it.
echo ============================================================
echo.
pause
