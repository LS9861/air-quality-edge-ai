#!/usr/bin/env bash
# Train across several seeds and print accuracy + per-class recall for each.
# A single seed is meaningless here: the same config has produced 27% and 93%.
set -u
cd /mnt/f/All_AboutProject/air-quality-edge-ai || exit 1
export PYTHONPATH=/mnt/f/All_AboutProject/air-quality-edge-ai
PY=/mnt/f/All_AboutProject/motor-health-edge-ai/venv_py312/bin/python

SEEDS="${SEEDS:-0 1 2 3 4}"
OUT="ml/artifacts/seed_sweep.txt"
: > "$OUT"

for s in $SEEDS; do
    echo "=== seed $s ===" | tee -a "$OUT"
    "$PY" -m ml.src.training.cnn_train \
        --data-root data/raw --split-by-file \
        --lr 3e-4 --patience 30 --epochs 120 --seed "$s" 2>&1 \
        | grep -E "Accuracy:|Per-class recall:" | tee -a "$OUT"
    # Keep every seed's metrics + checkpoint so make_plots --all can draw
    # each confusion matrix. Without this only the last seed survives.
    cp ml/artifacts/air_quality_cnn_metrics.json \
       "ml/artifacts/seed${s}_metrics.json" 2>/dev/null
    cp ml/artifacts/air_quality_cnn.pt \
       "ml/artifacts/seed${s}.pt" 2>/dev/null
done

echo
echo "Summary:"
grep "Accuracy:" "$OUT" | awk '{print $2}' | "$PY" -c "
import sys
v=[float(x) for x in sys.stdin]
m=sum(v)/len(v)
var=sum((x-m)**2 for x in v)/len(v)
print(f'  n={len(v)}  mean={m*100:.2f}%  std={(var**0.5)*100:.2f}%  min={min(v)*100:.1f}%  max={max(v)*100:.1f}%')
"
