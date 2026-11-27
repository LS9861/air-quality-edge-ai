#!/usr/bin/env bash
# Print decile medians for every file of a label, to see the shape of each.
set -u
cd /mnt/f/All_AboutProject/air-quality-edge-ai || exit 1
export PYTHONPATH=/mnt/f/All_AboutProject/air-quality-edge-ai
PY=/mnt/f/All_AboutProject/motor-health-edge-ai/venv_py312/bin/python
LABEL="${1:-moderate}"

for f in data/raw/"$LABEL"/*.csv; do
    echo "##### $(basename "$f")"
    "$PY" ml/src/training/deciles.py "$f" | grep -E '10%|30%|50%|70%|90%|100%'
    echo
done
