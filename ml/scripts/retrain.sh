#!/usr/bin/env bash
# Full retrain: sweep seeds, then regenerate every inspection plot.
#
#   bash ml/scripts/retrain.sh            # seeds 0-4
#   SEEDS="0 1" bash ml/scripts/retrain.sh
#
# Leaves plots in ml/plots/ and per-seed checkpoints in ml/artifacts/.
set -u
cd /mnt/f/All_AboutProject/air-quality-edge-ai || exit 1
export PYTHONPATH=/mnt/f/All_AboutProject/air-quality-edge-ai
PY=/mnt/f/All_AboutProject/motor-health-edge-ai/venv_py312/bin/python

echo "### 1. pre-flight: is the data sane?"
"$PY" -m ml.src.training.check_recordings --data-root data/raw || exit 1

echo
echo "### 2. seed sweep (a single seed is meaningless here)"
bash ml/scripts/seed_sweep.sh || exit 1

echo
echo "### 3. plots"
"$PY" -m ml.src.training.make_plots --all

echo
echo "Done. Look at ml/plots/seeds.png and ml/plots/separability.png first."
