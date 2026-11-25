"""Train/test splitting strategies.

Two modes, chosen via `PipelineConfig.split_mode`:

* "window" (legacy / default): a plain random split over window samples.
  Fast and fine for a mechanics sanity check, but if windows overlap or are
  adjacent within the same recording the split leaks information, and with a
  single file per class the train and test halves are literally the same
  session — the accuracy is then meaningless.

* "file": hold out whole recordings. Each class keeps at least one file in
  train; the seeded shuffle then moves whole files into the test set until the
  requested test fraction is reached. Every test sample comes from a recording
  the model never saw, which is the only honest estimate of real-world accuracy.

The split functions return plain index arrays so the caller can keep whatever
extra per-sample metadata (e.g. source filenames) it wants.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np


def _count_test_groups(group_sizes: Sequence[int], test_size: float) -> int:
    """How many whole groups (files) to move to test.

    Aim for ~`test_size` of all samples, but:
      * never move more than half the files (keeps train >= test), and
      * never leave the train side of a class empty (>=1 file stays in train)
        unless the class has a single file, in which case that file stays in
        TRAIN (test then has no example of it — the pipeline reports the class
        as unseen rather than silently dropping it from training).
    """
    n = len(group_sizes)
    if n <= 1:
        return 0

    target = test_size * int(sum(group_sizes))
    max_groups = min(n // 2, n - 1)

    chosen = 0
    moved = 0.0
    for size in group_sizes:
        if chosen >= max_groups:
            break
        # Stop once we are at/near target, but always take at least one group.
        if chosen > 0 and moved >= target * 0.5:
            break
        moved += size
        chosen += 1
    return chosen


def split_by_file(
    y: np.ndarray,
    sources: np.ndarray,
    test_size: float,
    random_state: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, List[str]]]:
    """Split sample indices so whole files land entirely in train or test.

    Returns (train_idx, test_idx, info); `info` =
    {"train": [files...], "test": [files...]}.
    """
    rng = np.random.default_rng(random_state)
    if len(sources) != len(y):
        raise ValueError("sources and y must have the same length")

    train_idx: List[int] = []
    test_idx: List[int] = []
    info: Dict[str, List[str]] = {"train": [], "test": []}

    for cls in np.unique(y):
        cls_idx = np.flatnonzero(y == cls)
        cls_sources = sources[cls_idx]
        files = list(dict.fromkeys(cls_sources))  # unique, stable order
        files = [files[i] for i in rng.permutation(len(files))]
        sizes = [int((cls_sources == f).sum()) for f in files]
        n_test = _count_test_groups(sizes, test_size)

        for f in files[:n_test]:
            test_idx.extend(cls_idx[cls_sources == f].tolist())
            info["test"].append(f)
        for f in files[n_test:]:
            train_idx.extend(cls_idx[cls_sources == f].tolist())
            info["train"].append(f)

    if not test_idx:
        raise ValueError(
            "File-level split produced an EMPTY test set. You need at least two "
            "recordings per class (or lower --test-size). Collect more sessions."
        )
    if not train_idx:
        raise ValueError("File-level split produced an EMPTY train set.")

    return (
        np.array(sorted(train_idx), dtype=int),
        np.array(sorted(test_idx), dtype=int),
        info,
    )


def source_counts(y: np.ndarray, sources: np.ndarray) -> Dict[str, int]:
    """Number of distinct source files per class index (as {label_idx_str: n})."""
    out: Dict[str, int] = {}
    for cls in np.unique(y):
        out[str(int(cls))] = len(set(sources[y == cls].tolist()))
    return out


def split_random(
    y: np.ndarray,
    test_size: float,
    random_state: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Legacy window-level random split (stratified when possible)."""
    from sklearn.model_selection import train_test_split

    idx = np.arange(len(y))
    _, counts = np.unique(y, return_counts=True)
    can_stratify = len(counts) > 1 and counts.min() >= 2

    train_idx, test_idx = train_test_split(
        idx,
        test_size=test_size,
        random_state=random_state,
        stratify=y if can_stratify else None,
    )
    return np.sort(train_idx), np.sort(test_idx)
