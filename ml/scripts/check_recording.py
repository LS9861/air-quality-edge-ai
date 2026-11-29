"""Assess one recording: is it in the n03 band we asked for?

Read-only, and safe on a file still being appended to.

Run: PYTHONPATH=. python ml/scripts/check_recording.py data/raw/moderate/moderate_6_20261129_095456.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

BAND_LO, BAND_HI = 450.0, 800.0


def main() -> int:
    p = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
        "data/raw/moderate/moderate_6_20261129_095456.csv")
    if not p.exists():
        print(f"not found: {p}")
        return 1

    df = pd.read_csv(p)
    df.columns = [c.strip() for c in df.columns]
    n = len(df)

    print(f"file    {p.name}")
    print(f"rows    {n}   ({n * 2 / 60.0:.1f} min at 2 s sampling)")
    print()

    if "n03" not in df.columns:
        print(f"no n03 column; columns are {list(df.columns)}")
        return 1

    v = df["n03"].astype(float).values
    print("n03 overall:")
    print(f"  min {v.min():.0f}  p05 {np.percentile(v, 5):.0f}  "
          f"median {np.median(v):.0f}  p95 {np.percentile(v, 95):.0f}  "
          f"max {v.max():.0f}")
    print()

    if n >= 50:
        meds = np.array([np.median(v[s:s + 50])
                         for s in range(0, n - 50 + 1, 50)])
        in_target = int(((meds >= BAND_LO) & (meds <= BAND_HI)).sum())
        below = int((meds < BAND_LO).sum())
        above = int((meds > BAND_HI).sum())
        print(f"windows so far: {len(meds)}   (stride 50, as the trainer sees them)")
        print(f"  {BAND_LO:.0f}-{BAND_HI:.0f}  target band      {in_target:>3}"
              "  <-- what we wanted")
        print(f"  < {BAND_LO:.0f}    really `good`    {below:>3}"
              + ("   <-- PROBLEM: not moderate" if below else ""))
        print(f"  > {BAND_HI:.0f}    solid moderate   {above:>3}")
        print()
        print("per-window medians:")
        print("  " + " ".join(f"{m:.0f}" for m in meds))
    else:
        print(f"only {n} rows; need 50 for a single window")

    print()
    print("sensor health:")
    for c in ("temp_c", "hum_pct", "mq135_raw"):
        if c in df.columns:
            s = df[c].astype(float)
            print(f"  {c:<10} min {s.min():.1f}  med {s.median():.1f}  "
                  f"max {s.max():.1f}")

    # -999 is the logger's "read failed" sentinel, not a temperature.
    for c in ("temp_c", "hum_pct", "mq135_raw"):
        if c in df.columns:
            s = df[c].astype(float).values
            bad = np.where(s == -999.0)[0]
            if len(bad):
                in_win = bad[bad < 50]
                print(f"  WARNING: {c} has {len(bad)} read-failure rows (-999);"
                      f" rows {bad.min()}-{bad.max()}"
                      + (f"  <-- {len(in_win)} inside FIRST window"
                         if len(in_win) else ""))

    zeros = int((v == 0).sum())
    if zeros:
        print(f"  WARNING: {zeros} rows of n03 == 0 (sensor dropout)")
    dup = int(df.duplicated().sum())
    if dup:
        print(f"  WARNING: {dup} duplicated rows")

    print()
    print("reference: good 177-411 | moderate 583-3900 | poor 5797+")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

