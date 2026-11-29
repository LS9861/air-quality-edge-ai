"""Verify mode-safe folds: both classes in val AND both good clusters in train.

The failure being prevented: holding out good_1 (low cluster) left the model
training on a `good` set drawn almost entirely from the high cluster, so it
called nothing good and fold 1 scored 65.7% with good recall 0.00.

Run: PYTHONPATH=. python ml/tests/test_mode_safe_folds.py
"""
from __future__ import annotations

import numpy as np

from ml.src.config import PipelineConfig
from ml.src.dataset import load_all
from ml.src.preprocess import clean, select_feature_columns
from ml.src.training.stage1_cv import (
    _build_split_data, _files_by_class, _mode_safe_fold_files,
    _split_good_clusters,
)


def main() -> int:
    cfg = PipelineConfig(data_root="data/raw", window_size=50, window_stride=50,
                         split_mode="file", three_way=True, random_state=42).resolve()
    combined, _ = load_all(cfg.data_root)
    combined = clean(combined, cfg)
    fcols = select_feature_columns(combined, cfg)

    by_class = _files_by_class(combined)
    low, high = _split_good_clusters(combined, by_class["good"])
    print(f"low cluster  ({len(low)}): {low}")
    print(f"high cluster ({len(high)}): {high}")
    folds = _mode_safe_fold_files(combined, by_class)
    print(f"\n{len(folds)} mode-safe folds\n")

    failures = 0
    for i, val_files in enumerate(folds, 1):
        d = _build_split_data(combined, fcols, cfg, val_files,
                              require_balanced_val=True)
        ng = int((d.y_val == 1).sum())
        nn = int((d.y_val == 0).sum())

        # Every low-cluster good file must survive into TRAIN (not val, not
        # test), otherwise that mode is starved and good recall collapses.
        low_in_train = [f for f in low if f in set(d.train_files)]
        missing_low = [f for f in low if f not in set(d.train_files)]

        leak = set(val_files) & set(d.train_files)
        in_test = set(val_files) & set(d.test_files)

        ok = (ng > 0 and nn > 0 and not leak and not in_test
              and not missing_low)
        failures += 0 if ok else 1
        print(f"fold {i}: val={val_files}")
        print(f"   val good={ng} not_good={nn} | train={len(d.y_train)} "
              f"test={len(d.y_test)}")
        print(f"   low-cluster good in train: {len(low_in_train)}/{len(low)}"
              + (f"  MISSING={missing_low}" if missing_low else ""))
        print(f"   test_files={d.test_files}")
        print(f"   leak={sorted(leak) or 'none'} in_test={sorted(in_test) or 'none'}"
              f"   [{'OK' if ok else 'FAIL'}]")

    print()
    print("RESULT:", "PASS" if failures == 0 else f"{failures} FOLD(S) FAILED")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
