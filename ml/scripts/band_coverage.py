"""How much of each class actually lands in the ambiguous 450-750 band?

The single fold that failed did so on a stretch of n03 583-724. Before asking
for more recordings, measure how many windows each EXISTING recording already
contributes to that band, so the request is specific and minimal.

Run: PYTHONPATH=. python ml/scripts/band_coverage.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BAND_LO, BAND_HI = 450.0, 750.0


def main() -> int:
    print(f"Windows whose per-window n03 median lands in "
          f"[{BAND_LO:.0f}, {BAND_HI:.0f}] - the band where every")
    print("remaining error occurs. Stride 50, window 50 (as in training).")
    print()

    total_in_band = 0
    for label in ("good", "moderate", "poor"):
        files = sorted(Path(f"data/raw/{label}").glob("*.csv"))
        if not files:
            continue
        print(f"{label.upper()}")
        for f in files:
            df = pd.read_csv(f)
            df.columns = [c.strip() for c in df.columns]
            if "n03" not in df.columns:
                continue
            v = df["n03"].astype(float).values
            if len(v) < 50:
                continue
            # Same stride-50 windows the trainer uses.
            meds = np.array([
                np.median(v[s:s + 50]) for s in range(0, len(v) - 50 + 1, 50)
            ])
            in_band = int(((meds >= BAND_LO) & (meds <= BAND_HI)).sum())
            total_in_band += in_band
            marker = "  <-- feeds the band" if in_band else ""
            print(f"  {f.name:<34} windows={len(meds):>3} "
                  f"med_min={meds.min():>6.0f} med_max={meds.max():>6.0f} "
                  f"in_band={in_band:>3}{marker}")
        print()

    print(f"TOTAL windows in the ambiguous band: {total_in_band}")
    print()
    print("Interpretation:")
    print("  If this number is tiny, the model has almost no examples there,")
    print("  which is exactly why it fails there and exactly what to record.")
    print("  Target: enough recordings to get ~100+ windows in this band.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
