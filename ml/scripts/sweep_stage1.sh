#!/usr/bin/env bash
# Sweep stage 1 (good vs not-good) over seeds.
#
# Why: the 3-class model gave 27%-93% depending only on the seed. A single run
# is meaningless here. This writes one metrics JSON per seed so we can report a
# mean +/- std for the ONE boundary the system actually learns.
#
# Usage (from repo root):
#   bash ml/scripts/sweep_stage1.sh              # seeds 0-9
#   bash ml/scripts/sweep_stage1.sh 10 19        # seeds 10-19
set -u

FIRST="${1:-0}"
LAST="${2:-9}"
PY="${PY:-/mnt/f/All_AboutProject/motor-health-edge-ai/venv_py312/bin/python}"
export PYTHONPATH="${PYTHONPATH:-.}"

mkdir -p ml/artifacts

echo "sweeping stage 1 over seeds ${FIRST}..${LAST}"
echo

for seed in $(seq "$FIRST" "$LAST"); do
    out="ml/artifacts/stage1_seed${seed}.pt"
    "$PY" -m ml.src.training.stage1_train \
        --data-root data/raw \
        --split-by-file \
        --seed "$seed" \
        --lr 3e-4 \
        --patience 30 \
        --epochs 120 \
        --quiet \
        --output-dir ml/artifacts \
        2>/dev/null >/dev/null || { echo "seed ${seed}: FAILED"; continue; }

    # stage1_train writes stage1_cnn.pt; rename per seed so they accumulate.
    mv -f ml/artifacts/stage1_cnn.pt "$out"
    mv -f ml/artifacts/stage1_cnn_metrics.json \
          "ml/artifacts/stage1_seed${seed}_metrics.json"

    "$PY" - "$seed" <<'EOF'
import json, sys
seed = sys.argv[1]
d = json.load(open(f"ml/artifacts/stage1_seed{seed}_metrics.json"))
r = d["per_class_recall"]
print(f"seed {seed:>2}  {d['accuracy']*100:6.2f}%   "
      f"not_good={r['not_good']:.2f}  good={r['good']:.2f}   "
      f"best_ep={d['best_epoch']}")
EOF
done

echo
"$PY" - <<'EOF'
import glob, json
import numpy as np

rows = []
for p in sorted(glob.glob("ml/artifacts/stage1_seed*_metrics.json")):
    d = json.load(open(p))
    rows.append((d["seed"], d["accuracy"], d["per_class_recall"]["good"],
                 d["per_class_recall"]["not_good"]))

if not rows:
    raise SystemExit("no stage1 metrics found")

acc = np.array([r[1] for r in rows]) * 100
good = np.array([r[2] for r in rows])
print("=" * 62)
print(f" STAGE 1 over {len(rows)} seeds")
print("=" * 62)
print(f" accuracy   mean {acc.mean():6.2f}%  std {acc.std():5.2f}  "
      f"min {acc.min():.2f}  max {acc.max():.2f}")
print(f" good recall mean {good.mean():6.2f}  std {good.std():5.2f}  "
      f"min {good.min():.2f}  max {good.max():.2f}")
zero = int((good <= 0.05).sum())
print(f" seeds with good recall ~0: {zero}/{len(rows)}")
EOF
