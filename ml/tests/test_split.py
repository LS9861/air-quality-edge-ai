"""Invariant tests for file-level splitting (no pytest required).

Run:  python ml/tests/test_split.py          (from repo root)
      python -m pytest ml/tests -q           (if pytest available)
"""
from __future__ import annotations

import os
import sys

import numpy as np

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from ml.src.split import split_by_file  # noqa: E402


def _build(per_class: dict[int, list[int]]) -> tuple[np.ndarray, np.ndarray]:
    y, s = [], []
    for cls, sizes in per_class.items():
        for j, rows in enumerate(sizes):
            y += [cls] * rows
            s += [f"cls{cls}_{j}.csv"] * rows
    return np.array(y), np.array(s, dtype=object)


def check(name: str, y, s, test_size: float = 0.25, rs: int = 42) -> None:
    tr, te, info = split_by_file(y, s, test_size, rs)
    train_files, test_files = set(s[tr]), set(s[te])

    # 1. No file may appear on both sides (the whole point).
    assert not (train_files & test_files), f"{name}: FILE IN BOTH SPLITS"
    # 2. Every window used exactly once.
    assert len(tr) + len(te) == len(y), f"{name}: windows lost or duplicated"
    assert set(tr).isdisjoint(set(te)), f"{name}: index overlap"
    # 3. Non-empty sides.
    assert len(tr) and len(te), f"{name}: empty split"
    # 4. Reported file lists are consistent with the indices.
    assert set(info["train"]) == train_files and set(info["test"]) == test_files

    per_class_train = np.bincount(y[tr], minlength=int(y.max()) + 1).tolist()
    print(
        f"  {name:34s} train={len(tr):>4} test={len(te):>4} "
        f"train/class={per_class_train} test_files={sorted(test_files)}"
    )


def test_all() -> None:
    print("file-level split invariants:")

    # Two files per class, very unequal lengths (100 vs 40 rows).
    y, s = _build({0: [100, 40], 1: [100, 40], 2: [100, 40]})
    check("2 files/class, unequal rows", y, s)

    # Four equal files per class.
    y, s = _build({0: [50] * 4, 1: [50] * 4, 2: [50] * 4})
    check("4 files/class, equal", y, s)

    # Three files/class with a large requested test fraction.
    y, s = _build({0: [30] * 3, 1: [30] * 3, 2: [30] * 3})
    check("3 files/class, test_size=0.5", y, s, test_size=0.5)

    # Single file per class: it stays in TRAIN, test set is empty -> must raise.
    y, s = _build({0: [2], 1: [2], 2: [2]})
    try:
        split_by_file(y, s, 0.25, 42)
    except ValueError as exc:
        print(f"  {'single file/class':34s} raises ValueError (expected): {exc}")
    else:
        raise AssertionError("single file/class should not produce an empty test set silently")

    # Extreme test sizes: still non-empty, never empty train of a class.
    for ts in (0.01, 0.99):
        y, s = _build({0: [10, 10], 1: [10, 10], 2: [10, 10]})
        check(f"2 files/class, test_size={ts}", y, s, test_size=ts)

    # Determinism: same seed -> identical split.
    y, s = _build({0: [20] * 3, 1: [20] * 3, 2: [20] * 3})
    a = split_by_file(y, s, 0.3, 7)
    b = split_by_file(y, s, 0.3, 7)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    print("  determinism (same seed)             ok")

    print("ALL SPLIT INVARIANTS PASS")


if __name__ == "__main__":
    test_all()
