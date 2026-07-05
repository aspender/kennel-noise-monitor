#!/bin/bash
# Create the project virtualenv and install the package (run on the Mac mini)
set -e
cd "$(dirname "$0")"
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
echo
echo "Done. Activate with:  source .venv/bin/activate"
echo "Then list audio devices:  knm devices"
