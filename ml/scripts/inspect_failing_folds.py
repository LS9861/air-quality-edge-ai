"""Inspect what the failing folds actually validate on.

Symptom being chased: for folds good_2 and good_3, val_loss is bit-identical
at every epoch (0.505 -> 0.505) and the run stops at epoch 1. A loss that
never moves while train_loss does fall means the validation set is degenerate,
not that early stopping is unlucky.
"""
from __future__ import annotations

import numpy as np

from ml.src.config import PipelineConfig
from ml.src.dataset import load_all
from ml.src.preprocess import clean, select_feature_columns
from ml.src.training.stage1_cv import _build_split_data


def main() -> int:
    cfg = PipelineConfig(data_root="data/raw", window_size=50, window_stride=50,
                         split_mode="file", three_way=True, random_state=42).resolve()
    combined, _ = load_all(cfg.data_root)
    combined = clean(combined, cfg)
    feature_cols = select_feature_columns(combined, cfg)

    print(f"{'fold':<28} {'n_tr':>5} {'n_val':>6} {'n_te':>5} "
          f"{'val not_good':>13} {'val good':>9} {'train good%':>12}")
    print("-" * 90)
    for val in ("good_1_20261125_121053.csv", "good_2_20261125_171225.csv",
                "good_3_20261125_212350.csv", "good_7_20261128_172953.csv"):
        d = _build_split_data(combined, feature_cols, cfg, val)
        vg = int((d.y_val == 1).sum())
        vn = int((d.y_val == 0).sum())
        tg = float(d.y_train.mean())
        print(f"{val[:27]:<28} {len(d.y_train):>5} {len(d.y_val):>6} "
              f"{len(d.y_test):>5} {vn:>13} {vg:>9} {tg*100:>11.1f}%")

        # A validation set with only one class cannot produce a meaningful
        # early-stopping signal: CrossEntropy on a constant target responds
        # only to the overall scale of the logits, not to the decision.
        if vn == 0 or vg == 0:
            print(f"{'':<28}   ^ DEGENERATE: validation is single-class")

    print()
    print("Also check: is the held-out file itself bimodal/hard?")
    for val in ("good_2_20261125_171225.csv", "good_3_20261125_212350.csv"):
        d = _build_split_data(combined, feature_cols, cfg, val)
        n03 = d.X_val[:, 6, :] * d.std[6] + d.mean[6]
        per_win = np.median(n03, axis=1)
        print(f"  {val[:27]}: val windows n03 median "
              f"min={per_win.min():.0f} med={np.median(per_win):.0f} "
              f"max={per_win.max():.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
