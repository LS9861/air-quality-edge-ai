"""Find the stable segment in a recording where the scene changes.

All four moderate recordings start polluted and settle clean. That is two
scenes in one file, which the single label cannot describe, so the model is
taught that n03~3500 is "moderate" while poor starts at 5797.

This locates the change point and reports how much of each file survives.

Usage:
    python -m ml.src.training.find_change_point --data-root data/raw
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Detect scene change points.")
    p.add_argument("--data-root", default="data/raw")
    p.add_argument("--label", default="moderate")
    p.add_argument("--window", type=int, default=60,
                   help="Samples per smoothing window (60 = 2 min)")
    p.add_argument("--ratio", type=float, default=2.0,
                   help="Call it a change when halves differ by more than this")
    return p.parse_args(argv)


def find_split(n03: np.ndarray, window: int, ratio: float):
    """Return the sample index of the largest sustained level change.

    Uses a smoothed series and scores every candidate cut by how different the
    median level either side is. Simple and auditable - no black box.
    """
    # Smooth with a centred rolling median to kill spikes.
    s = pd.Series(n03).rolling(window, center=True, min_periods=1).median().to_numpy()

    best_idx, best_score = None, 0.0
    margin = max(window * 2, len(s) // 10)

    for i in range(margin, len(s) - margin):
        left = np.median(s[max(0, i - margin):i])
        right = np.median(s[i:min(len(s), i + margin)])
        hi, lo = max(left, right), min(left, right)
        score = (hi + 1.0) / (lo + 1.0)
        if score > best_score:
            best_score, best_idx = score, i

    if best_idx is None or best_score < ratio:
        return None, best_score

    # Keep the CLEANER side: scene drift in these files goes polluted -> clean,
    # and the clean side is the one that matches the label.
    left = np.median(s[:best_idx])
    right = np.median(s[best_idx:])
    return best_idx, best_score


def main(argv=None):
    args = parse_args(argv)

    print("=" * 78)
    print(f" CHANGE-POINT SCAN  ({args.label})")
    print("=" * 78)
    print(f" {'file':<32}{'rows':>6}{'split':>7}{'ratio':>8}"
          f"{'left':>7}{'right':>7}{'keep':>7}")
    print("-" * 78)

    for path in sorted(glob.glob(os.path.join(args.data_root, args.label, "*.csv"))):
        df = pd.read_csv(path)
        df.columns = [c.strip() for c in df.columns]
        n03 = pd.to_numeric(df["n03"], errors="coerce").interpolate().to_numpy()

        idx, score = find_split(n03, args.window, args.ratio)
        name = os.path.basename(path)

        if idx is None:
            print(f" {name:<32}{len(df):>6}{'-':>7}{score:>7.1f}x"
                  f"{'':>7}{'':>7}{'all':>7}")
            continue

        left = float(np.median(n03[:idx]))
        right = float(np.median(n03[idx:]))
        # Keep the side with LOWER pollution (closer to "moderate" not "poor").
        if left <= right:
            keep_from, keep_to = 0, idx
            kept = idx
        else:
            keep_from, keep_to = idx, len(df)
            kept = len(df) - idx

        print(f" {name:<32}{len(df):>6}{idx:>7}{score:>7.1f}x"
              f"{left:>7.0f}{right:>7.0f}{kept:>7}")

    print()
    print("keep = rows on the cleaner side of the change point.")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
