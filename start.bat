@echo off
REM WhisperX Service Startup (Windows)
REM Prerequisites: Python 3.10+, pip installed

cd /d "%~dp0"

REM Create virtual environment if it doesn't exist
if not exist "venv" (
    echo Creating virtual environment...
    python -m venv venv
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
