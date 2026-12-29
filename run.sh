#!/usr/bin/env bash
# One-command runner for Linux/macOS.  Usage: ./run.sh [--mode smoke|quick|full] [other run_all.py options]
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install torch torchvision
  .venv/bin/python -m pip install -r requirements.txt -r requirements-ai.txt
fi
.venv/bin/python run_all.py "$@"
