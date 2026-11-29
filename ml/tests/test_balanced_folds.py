"""Check balanced folds are built and split correctly, without training.

Guards the two things that would silently invalidate the result:
  1. every fold's validation set contains BOTH classes,
  2. no validation file leaks into that fold's training set.
"""
from __future__ import annotations

import numpy as np

from ml.src.config import PipelineConfig
from ml.src.dataset import load_all
from ml.src.preprocess import clean, select_feature_columns
from ml.src.training.stage1_cv import (
    _balanced_fold_files, _build_split_data, _files_by_class,
)


def main() -> int:
    cfg = PipelineConfig(data_root="data/raw", window_size=50, window_stride=50,
                         split_mode="file", three_way=True, random_state=42).resolve()
    combined, _ = load_all(cfg.data_root)
    combined = clean(combined, cfg)
    fcols = select_feature_columns(combined, cfg)

    by_class = _files_by_class(combined)
    print("files per class:")
    for c, fs in by_class.items():
        print(f"  {c:<9} {len(fs)}  {fs}")
    folds = _balanced_fold_files(by_class)
    print(f"\n{len(folds)} balanced folds\n")

    failures = 0
    for i, val_files in enumerate(folds, 1):
        d = _build_split_data(combined, fcols, cfg, val_files,
                              require_balanced_val=True)
        ng = int((d.y_val == 1).sum())
        nn = int((d.y_val == 0).sum())

        leak = set(val_files) & set(d.train_files)
        in_test = set(val_files) & set(d.test_files)

        ok = ng > 0 and nn > 0 and not leak and not in_test
        failures += 0 if ok else 1
        print(f"fold {i}: val={val_files}")
        print(f"   val good={ng} not_good={nn}  train={len(d.y_train)} "
              f"test={len(d.y_test)}  test_files={d.test_files}")
        print(f"   leak into train: {sorted(leak) or 'none'}"
              f"   | in test: {sorted(in_test) or 'none'}"
              f"   [{'OK' if ok else 'FAIL'}]")

    print()
    print("RESULT:", "PASS" if failures == 0 else f"{failures} FOLD(S) FAILED")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
