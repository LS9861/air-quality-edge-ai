"""Interrogate the 100% result: is it real, or is a fold leaking?

100.00% on every fold with std 0.00 is the sort of number that means either
"the problem is easy" or "the evaluation is broken". This checks the specific
ways it could be broken.

Run: PYTHONPATH=. python ml/scripts/audit_modesafe_result.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ml.src.config import PipelineConfig
from ml.src.dataset import load_all
from ml.src.preprocess import clean, select_feature_columns
from ml.src.training.stage1_cv import (
    _build_split_data, _files_by_class, _mode_safe_fold_files,
)


def main() -> int:
    cfg = PipelineConfig(data_root="data/raw", window_size=50, window_stride=50,
                         split_mode="file", three_way=True, random_state=42).resolve()
    combined, _ = load_all(cfg.data_root)
    combined = clean(combined, cfg)
    fcols = select_feature_columns(combined, cfg)
    folds = _mode_safe_fold_files(combined, _files_by_class(combined))

    print("1. TEST-SET OVERLAP ACROSS FOLDS")
    print("   If the same file is the test set in most folds, the 100% is one")
    print("   easy file scored repeatedly, not four independent results.")
    seen: dict[str, int] = {}
    for i, vf in enumerate(folds, 1):
        d = _build_split_data(combined, fcols, cfg, vf, require_balanced_val=True)
        print(f"   fold {i}: {d.test_files}")
        for t in d.test_files:
            seen[t] = seen.get(t, 0) + 1
    print("   appearance count across folds:")
    for f, n in sorted(seen.items(), key=lambda kv: -kv[1]):
        print(f"     {f:<36} {n}/{len(folds)}")

    print()
    print("2. ARE TRAIN/VAL/TEST DISJOINT? (unconditional)")
    bad = 0
    for i, vf in enumerate(folds, 1):
        d = _build_split_data(combined, fcols, cfg, vf, require_balanced_val=True)
        tr, va, te = set(d.train_files), set(d.val_files), set(d.test_files)
        overlaps = (tr & va) | (tr & te) | (va & te)
        if overlaps:
            bad += 1
            print(f"   fold {i}: OVERLAP {sorted(overlaps)}")
    print(f"   folds with any overlap: {bad}/{len(folds)}")

    print()
    print("3. IS ANY TEST FILE ALSO A VAL FILE IN ANOTHER FOLD?")
    print("   That is allowed for CV, but means 'held out' is per-fold only.")
    val_sets = [set(v) for v in folds]
    for i, vf in enumerate(folds, 1):
        d = _build_split_data(combined, fcols, cfg, vf, require_balanced_val=True)
        for t in d.test_files:
            other = [j + 1 for j, vs in enumerate(val_sets) if t in vs and j + 1 != i]
            if other:
                print(f"   fold {i}: test {t} is VAL in fold(s) {other}")

    print()
    print("4. CLASS BALANCE OF EACH TEST SET")
    for i, vf in enumerate(folds, 1):
        d = _build_split_data(combined, fcols, cfg, vf, require_balanced_val=True)
        npos = int((d.y_test == 1).sum())
        nneg = int((d.y_test == 0).sum())
        print(f"   fold {i}: test good={npos} not_good={nneg} "
              f"(total {len(d.y_test)})")

    print()
    print("5. HOW SEPARABLE ARE THE CLASSES IN THE TEST WINDOWS?")
    print("   If raw n03 alone separates them, the CNN is barely necessary and")
    print("   100% is unsurprising rather than suspicious.")
    for i, vf in enumerate(folds, 1):
        d = _build_split_data(combined, fcols, cfg, vf, require_balanced_val=True)
        n03 = d.X_test[:, fcols.index("n03"), :] * d.std[fcols.index("n03")] \
            + d.mean[fcols.index("n03")]
        per_win = np.median(n03, axis=1)
        g = per_win[d.y_test == 1]
        n = per_win[d.y_test == 0]
        print(f"   fold {i}: good n03 {g.min():.0f}-{g.max():.0f} | "
              f"not_good n03 {n.min():.0f}-{n.max():.0f} | "
              f"gap={n.min() - g.max():.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
