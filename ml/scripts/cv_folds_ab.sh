#!/usr/bin/env bash
# Re-run ONLY the CV folds that stalled, to test one hypothesis cheaply.
#
# Why: full leave-one-file-out CV gave 5/7 folds at 100% and 2/7 at 67.44%
# (val = good_2, good_3, both best_epoch=1, not_good recall 0.51 with all of
# that error going to `good`). The name "overfitting" tempts because good_2 and
# good_3 sit at n03 156-236 while every other fold draws a HIGHER good file for
# val - but a coincidence is not a cause until tested. So change ONE variable
# at a time (L2 strength) and read train/val/test loss together.
#
# Usage (from repo root, via wsl):
#   wsl -e bash -lc "bash ml/scripts/cv_folds_ab.sh"
set -u

PY="${PY:-/mnt/f/All_AboutProject/motor-health-edge-ai/venv_py312/bin/python}"
export PYTHONPATH="${PYTHONPATH:-.}"

run_fold () {  # $1=val-file-substring  $2=weight-decay  $3=tag
    local val="$1" wd="$2" tag="$3"
    "$PY" -m ml.scripts.cv_single_fold \
        --val "$val" --weight-decay "$wd" --tag "$tag" \
        2>/dev/null | grep -E "^(FOLD|  |==)" || echo "  fold $val FAILED"
}

echo "=== weight_decay = 1e-3 (the CV default) ==="
run_fold good_2 1e-3 wd3
run_fold good_3 1e-3 wd3
echo
echo "=== weight_decay = 1e-2 (10x stronger L2) ==="
run_fold good_2 1e-2 wd2
run_fold good_3 1e-2 wd2
echo
echo "=== weight_decay = 0.0 (no L2 at all) ==="
run_fold good_2 0.0  wd0
run_fold good_3 0.0  wd0
