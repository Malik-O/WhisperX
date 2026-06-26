#!/bin/bash
# WhisperX Service Startup (Linux/macOS)
# Prerequisites: Python 3.10-3.13 (NOT 3.14+ — WhisperX is incompatible)

cd "$(dirname "$0")"

# Find a compatible Python version (3.10-3.13)
PY_CMD=""
for cmd in python3.13 python3.12 python3.11 python3.10 python3; do
    if command -v "$cmd" &>/dev/null; then
        ver=$("$cmd" --version 2>&1 | grep -oP '3\.1[0-3]')
        if [ -n "$ver" ]; then
            PY_CMD="$cmd"
            echo "Found $("$cmd" --version) via $cmd"
            break
        fi
    fi
done

if [ -z "$PY_CMD" ]; then
    echo ""
    echo "ERROR: No compatible Python found!"
    echo "WhisperX requires Python 3.10, 3.11, 3.12, or 3.13."
    echo "Please install Python 3.12 from https://www.python.org/downloads/release/python-3120/"
    echo ""
    exit 1
fi

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "Creating virtual environment with $PY_CMD..."
    "$PY_CMD" -m venv venv
fi

# Activate venv
source venv/bin/activate

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt

# Check for HF_TOKEN
if [ -z "$HF_TOKEN" ]; then
    echo ""
    echo "WARNING: HF_TOKEN environment variable is not set!"
    echo "Diarization will be skipped. Set it with:"
    echo "  export HF_TOKEN=hf_your_token_here"
    echo ""
fi

# Start the service
echo "Starting WhisperX service on port 5001..."
python app.py
