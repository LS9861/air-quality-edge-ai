"""Per-file sanity check for every recording.

Catches the failure modes that have actually happened in this project:
a recording labelled good that contains polluted air, a scene that changed
mid-recording, and gaps in the timestamp column.

Usage:
    python -m ml.src.training.check_recordings --data-root data/raw
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd

# Measured ranges from the 3-file baseline (PROGRESS.md section 2).
EXPECTED = {
    "good": (147, 280),
    "moderate": (632, 3372),
    "poor": (7249, 16545),
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Per-file recording sanity check.")
    p.add_argument("--data-root", default="data/raw")
    p.add_argument("--dt-ms", type=int, default=2000,
                   help="Expected sample spacing")
    return p.parse_args(argv)


def check_file(path: str, dt_ms: int):
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    out = {"rows": len(df), "problems": []}

    n03 = pd.to_numeric(df["n03"], errors="coerce")

    # Timestamp continuity
    if "timestamp_ms" in df.columns:
        ts = pd.to_numeric(df["timestamp_ms"], errors="coerce").dropna()
        dt = ts.diff().dropna()
        gaps = int((dt > dt_ms * 1.5).sum())
        out["gaps"] = gaps
        if gaps:
            out["problems"].append(f"{gaps} timestamp gaps")
        out["minutes"] = float(ts.iloc[-1] - ts.iloc[0]) / 60000.0
    else:
        out["minutes"] = len(df) * dt_ms / 60000.0

    out["n03_median"] = float(n03.median())
    out["n03_p05"] = float(n03.quantile(0.05))
    out["n03_p95"] = float(n03.quantile(0.95))

    # Trend vs scene switch. A monotonic decay (room clearing) is legitimate -
    # every moderate recording has it - so compare the level against the
    # class range, not the first vs last sample. Only a large RISE, or a
    # non-monotonic jump, suggests two different scenes in one file.
    k = max(1, len(n03) // 10)
    first = float(n03.iloc[:k].median())
    last = float(n03.iloc[-k:].median())
    out["first"] = first
    out["last"] = last

    # Monotonic fractions: how often the decile medians move the same way.
    deciles = [float(n03.iloc[i * len(n03) // 10:(i + 1) * len(n03) // 10].median())
               for i in range(10)]
    steps = np.diff(deciles)
    monotonic = bool(np.all(steps <= 0) or np.all(steps >= 0))
    out["monotonic"] = monotonic

    rise = (last + 1.0) / (first + 1.0)
    if rise > 3.0:
        out["problems"].append(
            f"n03 rose {rise:.1f}x across the file ({first:.0f}->{last:.0f})")
    elif not monotonic and (max(deciles) + 1.0) / (min(deciles) + 1.0) > 2.5:
        out["problems"].append("non-monotonic level jumps (possible scene change)")

    return out


def main(argv=None):
    args = parse_args(argv)

    labels = sorted(
        d for d in os.listdir(args.data_root)
        if os.path.isdir(os.path.join(args.data_root, d)) and not d.startswith("_")
    )

    print("=" * 78)
    print(" PER-FILE RECORDING CHECK")
    print("=" * 78)
    print(f" {'file':<32}{'rows':>6}{'min':>7}{'n03p05':>8}{'n03med':>8}"
          f"{'n03p95':>8}{'shape':>9}")
    print("-" * 78)

    issues = []
    for lbl in labels:
        lo, hi = EXPECTED.get(lbl, (0, 1e18))
        for path in sorted(glob.glob(os.path.join(args.data_root, lbl, "*.csv"))):
            r = check_file(path, args.dt_ms)
            name = os.path.basename(path)
            flag = ""
            # Is the file's median inside a plausible range for its label?
            # Wide bound: recordings legitimately decay from a higher start.
            if not (lo * 0.5 <= r["n03_median"] <= hi):
                flag = " <-- OUT OF RANGE"
                issues.append(
                    f"{name}: n03 median {r['n03_median']:.0f} not plausible "
                    f"for '{lbl}' (expected up to {hi:.0f})")
            shape = "flat" if r["monotonic"] and abs(
                r["last"] - r["first"]) < 0.5 * max(r["first"], r["last"]) else (
                "decay" if r["monotonic"] else "mixed")
            print(f" {name:<32}{r['rows']:>6}{r['minutes']:>7.0f}"
                  f"{r['n03_p05']:>8.0f}{r['n03_median']:>8.0f}"
                  f"{r['n03_p95']:>8.0f}{shape:>9}{flag}")
            for p in r["problems"]:
                issues.append(f"{name}: {p}")

    print()
    if issues:
        print("ISSUES:")
        for i in issues:
            print(f"  ! {i}")
    else:
        print("No issues found.")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
