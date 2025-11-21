#!/usr/bin/env bash
# scripts/run_local.sh
set -e

# activate venv first (run from project root)
echo "Starting local workflow..."
python3 -m pip install --upgrade pip
pip install -r requirements.txt

# Generate synthetic data if missing
python3 src/generate_synthetic_data.py

# Train model
python3 -m src.train

# Start API (in this script we run in background)
python3 api/app.py
