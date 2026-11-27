"""Print decile medians of n03 for a recording, to see its actual shape."""
import sys

import pandas as pd

path = sys.argv[1]
df = pd.read_csv(path)
df.columns = [c.strip() for c in df.columns]
n = pd.to_numeric(df["n03"], errors="coerce")

print(f"file  : {path}")
print(f"rows  : {len(n)}")
print(f"overall median: {n.median():.0f}")
print()
print("decile medians of n03:")
for i in range(10):
    lo = i * len(n) // 10
    hi = (i + 1) * len(n) // 10
    seg = n.iloc[lo:hi]
    mins = (hi - lo) * 2 / 60.0
    print(f"  {(i + 1) * 10:3d}%  median={seg.median():8.0f}   (t={mins:5.1f} min)")
