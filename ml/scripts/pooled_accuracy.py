"""Pooled accuracy across the 7 leave-one-file-out folds.

Why pooled matters: the per-fold mean treats a 45-window fold and a 67-window
fold as equally important. Pooling sums the confusion matrices, so the headline
number reflects windows, not folds. Both are reported because they answer
different questions - "how good is a randomly chosen fold" vs "how good is the
model on a randomly chosen window".
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def main() -> int:
    art = Path("ml/artifacts")
    pooled = np.zeros((2, 2), dtype=int)
    accs, not_good_rec = [], []

    print(f"{'held-out file':<36} {'n':>5} {'acc':>8} {'not_good':>10}")
    print("-" * 66)
    for f in sorted(art.glob("stage1_eval_good_*_metrics.json")):
        d = json.loads(f.read_text())
        cm = np.array(d["confusion"])
        pooled += cm
        accs.append(d["accuracy"])
        not_good_rec.append(d["per_class_recall"]["not_good"])
        val = (d.get("val_files") or ["?"])[0]
        print(f"{val[:35]:<36} {cm.sum():>5} {d['accuracy']*100:>7.2f}% "
              f"{d['per_class_recall']['not_good']:>10.2f}")

    n = pooled.sum()
    acc = np.trace(pooled) / n
    a = np.array(accs)
    r = np.array(not_good_rec)

    print("-" * 66)
    print(f"pooled confusion  {pooled.tolist()}   (rows=true, cols=pred)")
    print(f"  labels [not_good, good]")
    print()
    print(f"POOLED accuracy       {acc*100:.2f}%   ({np.trace(pooled)}/{n} windows)")
    print(f"per-fold mean acc     {a.mean()*100:.2f}%  std {a.std():.2f}  "
          f"min {a.min()*100:.2f}  max {a.max()*100:.2f}")
    print(f"per-fold not_good rec {r.mean():.3f}  std {r.std():.3f}  "
          f"min {r.min():.3f}  max {r.max():.3f}")
    print()
    print("Interpretation:")
    print(f"  good     recall {(pooled[1,1]/pooled[1].sum()):.3f} - the model almost")
    print("           never misses good air")
    print(f"  not_good recall {(pooled[0,0]/pooled[0].sum()):.3f} - THIS is the weak")
    print("           spot: a large share of moderate/poor windows are called good")
    print(f"  false-good rate {(pooled[0,1]/pooled[0].sum()):.3f} of all")
    print("           not-good windows are silently reported as GOOD air")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
