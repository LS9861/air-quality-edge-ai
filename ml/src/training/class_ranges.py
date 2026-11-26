"""Print per-class channel ranges from the raw recordings.

Answers questions like "what n03 value means poor?" from the data rather than
from the placeholder thresholds in display.cpp.

Usage:
    python -m ml.src.training.class_ranges --data-root data/raw
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd

CHANNELS = ["n03", "n05", "n10", "n25", "pm25_atm", "pm10_atm", "mq135_raw"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Per-class channel ranges.")
    p.add_argument("--data-root", default="data/raw")
    p.add_argument("--channels", nargs="*", default=CHANNELS)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    labels = sorted(
        d for d in os.listdir(args.data_root)
        if os.path.isdir(os.path.join(args.data_root, d)) and not d.startswith("_")
    )

    per_class = {}
    for lbl in labels:
        frames = []
        for path in sorted(glob.glob(os.path.join(args.data_root, lbl, "*.csv"))):
            df = pd.read_csv(path)
            df.columns = [c.strip() for c in df.columns]
            frames.append(df)
        if not frames:
            continue
        per_class[lbl] = pd.concat(frames, ignore_index=True)

    for ch in args.channels:
        if not all(ch in df.columns for df in per_class.values()):
            continue
        print(f"\n{'=' * 66}")
        print(f" {ch}")
        print(f"{'=' * 66}")
        print(f" {'class':<10}{'min':>9}{'p05':>9}{'median':>9}"
              f"{'p95':>9}{'max':>9}{'mean':>9}")
        rows = {}
        for lbl, df in per_class.items():
            v = pd.to_numeric(df[ch], errors="coerce").dropna().to_numpy()
            if v.size == 0:
                continue
            rows[lbl] = v
            print(f" {lbl:<10}{v.min():>9.0f}{np.percentile(v, 5):>9.0f}"
                  f"{np.median(v):>9.0f}{np.percentile(v, 95):>9.0f}"
                  f"{v.max():>9.0f}{v.mean():>9.0f}")

        # Suggested cut points: midpoint of the gap between p95 of the lower
        # class and p05 of the higher class. Only meaningful if they do not
        # overlap.
        ordered = [l for l in ("good", "moderate", "poor") if l in rows]
        if len(ordered) == 3:
            g, m, p = (rows[c] for c in ordered)
            g_hi = np.percentile(g, 95)
            m_lo, m_hi = np.percentile(m, 5), np.percentile(m, 95)
            p_lo = np.percentile(p, 5)
            print()
            if m_lo > g_hi:
                cut1 = (g_hi + m_lo) / 2
                print(f" good -> moderate cut : {cut1:>8.0f}"
                      f"   (good p95 {g_hi:.0f}, moderate p05 {m_lo:.0f})")
            else:
                print(f" good/moderate OVERLAP: good p95 {g_hi:.0f} > "
                      f"moderate p05 {m_lo:.0f}")
            if p_lo > m_hi:
                cut2 = (m_hi + p_lo) / 2
                print(f" moderate -> poor cut : {cut2:>8.0f}"
                      f"   (moderate p95 {m_hi:.0f}, poor p05 {p_lo:.0f})")
            else:
                print(f" moderate/poor OVERLAP: moderate p95 {m_hi:.0f} > "
                      f"poor p05 {p_lo:.0f}")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
