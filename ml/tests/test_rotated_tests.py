"""Verify test-set rotation: distinct tests, no val leakage, no starvation.

The point of rotation is that fold i tests different files from fold j. The
risks it introduces are:
  1. a rotated pick lands on a file that is in THIS fold's validation set
     (train/val/test overlap),
  2. a rotated pick removes all low-cluster `good` files from train.

Run: PYTHONPATH=. python ml/tests/test_rotated_tests.py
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


def collect(cfg, combined, fcols, folds, low, rotate: bool):
    out = []
    for k, vf in enumerate(folds, 1):
        d = _build_split_data(combined, fcols, cfg, vf,
                              require_balanced_val=True,
                              test_shift=k - 1, rotate_test=rotate)
        out.append(d)
    return out


def report(tag, folds, ds, low):
    print("=" * 74)
    print(f" {tag}")
    print("=" * 74)
    seen = {}
    failures = 0
    for k, d in enumerate(ds, 1):
        tr, va, te = set(d.train_files), set(d.val_files), set(d.test_files)
        overlap = (tr & va) | (tr & te) | (va & te)
        missing_low = [f for f in low if f not in tr]
        ok = not overlap and not missing_low
        failures += 0 if ok else 1
        print(f" fold {k}: test={sorted(te)}")
        if overlap:
            print(f"   OVERLAP {sorted(overlap)}")
        if missing_low:
            print(f"   LOW-CLUSTER MISSING FROM TRAIN {missing_low}")
        for t in te:
            seen[t] = seen.get(t, 0) + 1

    print(f" test-file reuse across {len(ds)} folds:")
    for f, n in sorted(seen.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"   {f:<38} {n}/{len(ds)}")
    distinct = len(seen)
    print(f" distinct test files used: {distinct}")
    print(f" RESULT: {'PASS' if failures == 0 else f'{failures} FOLD(S) FAILED'}")
    return failures, distinct


def main() -> int:
    cfg = PipelineConfig(data_root="data/raw", window_size=50, window_stride=50,
                         split_mode="file", three_way=True, random_state=42).resolve()
    combined, _ = load_all(cfg.data_root)
    combined = clean(combined, cfg)
    fcols = select_feature_columns(combined, cfg)
    folds = _mode_safe_fold_files(combined, _files_by_class(combined))
    low, _ = _split_good_clusters(combined, _files_by_class(combined)["good"])

    d0 = collect(cfg, combined, fcols, folds, low, rotate=False)
    f1, n1 = report("WITHOUT rotation (previous behaviour)", folds, d0, low)
    print()
    d1 = collect(cfg, combined, fcols, folds, low, rotate=True)
    f2, n2 = report("WITH rotation (--rotate-test)", folds, d1, low)

    print()
    print("SUMMARY")
    print(f"  distinct test files:  before={n1}  after={n2}")
    print(f"  fold failures:        before={f1}  after={f2}")
    return 0 if f2 == 0 else 1


# --- pytest entry points -------------------------------------------------
# The module above is a narrative script. These thin wrappers let `pytest
# ml/tests` actually execute the same checks instead of collecting nothing.

def _build(rotate: bool):
    cfg = PipelineConfig(data_root="data/raw", window_size=50,
                         window_stride=50, split_mode="file",
                         three_way=True, random_state=42).resolve()
    combined, _ = load_all(cfg.data_root)
    combined = clean(combined, cfg)
    fcols = select_feature_columns(combined, cfg)
    by_class = _files_by_class(combined)
    folds = _mode_safe_fold_files(combined, by_class)
    low, _ = _split_good_clusters(combined, by_class["good"])
    return collect(cfg, combined, fcols, folds, low, rotate=rotate), low


def test_rotation_has_no_split_overlap():
    """No file may appear in two splits of the same fold."""
    ds, _ = _build(rotate=True)
    for k, d in enumerate(ds, 1):
        tr, va, te = set(d.train_files), set(d.val_files), set(d.test_files)
        assert not (tr & va), f"fold {k}: train/val overlap {tr & va}"
        assert not (tr & te), f"fold {k}: train/test overlap {tr & te}"
        assert not (va & te), f"fold {k}: val/test overlap {va & te}"


def test_rotation_keeps_low_cluster_in_train():
    """All low-cluster good files must stay in training in every fold."""
    ds, low = _build(rotate=True)
    assert low, "expected a low good cluster to exist"
    for k, d in enumerate(ds, 1):
        missing = [f for f in low if f not in set(d.train_files)]
        assert not missing, f"fold {k}: low-cluster missing from train {missing}"


def test_rotation_uses_distinct_test_files():
    """Rotation must test more distinct files than the non-rotated draw."""
    rot, _ = _build(rotate=True)
    plain, _ = _build(rotate=False)
    n_rot = len({f for d in rot for f in d.test_files})
    n_plain = len({f for d in plain for f in d.test_files})
    assert n_rot > n_plain, (
        f"rotation did not increase test diversity: {n_plain} -> {n_rot}")


if __name__ == "__main__":
    raise SystemExit(main())
