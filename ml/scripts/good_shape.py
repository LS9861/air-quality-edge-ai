"""Decile mean of n03 for every good recording, to see scene shape.

Run:  PYTHONPATH=. python -m ml.scripts.good_shape
"""
from __future__ import annotations

import glob
import os

import pandas as pd


def main() -> None:
    root = os.path.join("data", "raw", "good")
    for path in sorted(glob.glob(os.path.join(root, "*.csv"))):
        df = pd.read_csv(path)
        df.columns = [c.strip() for c in df.columns]
        col = "n03" if "n03" in df.columns else df.columns[0]
        v = df[col].astype(float).values
        n = len(v)
        dec = [v[i * n // 10:(i + 1) * n // 10].mean() for i in range(10)]
        name = os.path.basename(path)
        print(f"{name:32s} min={v.min():6.0f} max={v.max():6.0f}")
        print("   deciles: " + " ".join(f"{d:5.0f}" for d in dec))


if __name__ == "__main__":
    main()
