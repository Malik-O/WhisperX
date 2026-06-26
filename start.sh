#!/bin/bash
# WhisperX Service Startup (Linux/macOS)
# Prerequisites: Python 3.10+, pip installed

cd "$(dirname "$0")"

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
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
