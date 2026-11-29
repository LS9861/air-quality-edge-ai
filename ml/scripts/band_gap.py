"""Where exactly is the coverage thin inside the ambiguous 450-750 band?

Breaks each recording's stride-50 window medians into sub-bands so we can
record the MINIMUM additional air that actually closes the gap, instead of
just asking for 'more moderate'.

Run: PYTHONPATH=. ./venv_py312/bin/python ml/scripts/band_gap.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

EDGES = [450, 500, 550, 600, 650, 700, 750]


def windows(f: Path) -> np.ndarray:
    df = pd.read_csv(f)
    df.columns = [c.strip() for c in df.columns]
    if "n03" not in df.columns:
        return np.array([])
    v = df["n03"].astype(float).values
    if len(v) < 50:
        return np.array([])
    return np.array([np.median(v[s:s + 50]) for s in range(0, len(v) - 50 + 1, 50)])


def main() -> int:
    # Collect moderate-band windows from ALL classes that fall in 450-750.
    rows = []
    for label in ("good", "moderate", "poor"):
        for f in sorted(Path(f"data/raw/{label}").glob("*.csv")):
            meds = windows(f)
            if not len(meds):
                continue
            for m in meds:
                if 450 <= m <= 750:
                    rows.append((label, f.name, m))
    df = pd.DataFrame(rows, columns=["label", "file", "med"])

    print("Sub-band counts inside 450-750 (stride-50 windows), split by true label:")
    print()
    header = f"{'range':>10} | {'good':>5} | {'moderate':>8} | {'total':>5}"
    print(header)
    print("-" * len(header))
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        sub = df[(df.med >= lo) & (df.med < hi)]
        g = int((sub.label == "good").sum())
        m = int((sub.label == "moderate").sum())
        print(f"{lo:>4}-{hi:<4} | {g:>5} | {m:>8} | {len(sub):>5}")

    print()
    total = len(df)
    print(f"TOTAL windows in 450-750: {total}  (goal: 100)")
    print(f"STILL NEEDED: {max(0, 100 - total)} windows")
    print()
    # 1 file at stride 50 = 1 window per 50 rows = 100 s of clean air.
    print("A 20-minute clean recording at stride 50 = ~11 windows.")
    print("A 30-minute clean recording at stride 50 = ~17 windows.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
