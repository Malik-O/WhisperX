@echo off
REM WhisperX Service Startup (Windows)
REM Prerequisites: Python 3.10-3.13 (NOT 3.14+ — WhisperX is incompatible)

cd /d "%~dp0"

REM Find a compatible Python version (3.10-3.13)
set PY_CMD=

REM Try py launcher first (most reliable on Windows)
for %%v in (3.13 3.12 3.11 3.10) do (
    py -%%v --version >nul 2>&1
    if not errorlevel 1 (
        set PY_CMD=py -%%v
        echo Found Python %%v via py launcher
        goto :found_python
    )
)

REM Fallback: check if default python is compatible
python --version 2>nul | findstr /R "3\.1[0-3]\." >nul
if not errorlevel 1 (
    set PY_CMD=python
    echo Found compatible default Python
    goto :found_python
)

echo.
echo ERROR: No compatible Python found!
echo WhisperX requires Python 3.10, 3.11, 3.12, or 3.13.
echo You have Python 3.14+ which is NOT compatible.
echo.
echo Please install Python 3.12 from https://www.python.org/downloads/release/python-3120/
echo Make sure to check "Add Python to PATH" during installation.
echo.
exit /b 1

:found_python

REM Create virtual environment if it doesn't exist
if not exist "venv" (
    echo Creating virtual environment with %PY_CMD%...
    %PY_CMD% -m venv venv
)

REM Activate venv
call venv\Scripts\activate.bat

REM Install dependencies
echo Installing dependencies...
pip install -r requirements.txt

REM Check for HF_TOKEN
if "%HF_TOKEN%"=="" (
    echo.
    echo WARNING: HF_TOKEN environment variable is not set!
    echo Diarization will be skipped. Set it with:
    echo   set HF_TOKEN=hf_your_token_here
    echo.
)

REM Start the service
echo Starting WhisperX service on port 5001...
python app.py
