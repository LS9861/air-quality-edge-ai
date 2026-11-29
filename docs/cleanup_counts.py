"""Derive the exact cleanup numbers for the manual's chapter 11."""
import os

ARCH = "archive/artifacts_20261129"
LIVE = "ml/artifacts"


def walk(root):
    out = []
    for dp, _, fs in os.walk(root):
        for f in fs:
            out.append(os.path.relpath(os.path.join(dp, f), root))
    return out


arch = set(walk(ARCH))
live = set(walk(LIVE))
removed = arch - live

print(f"archived snapshot files : {len(arch)}")
print(f"live files now          : {len(live)}")
print(f"files removed           : {len(removed)}")
print(f"live files not archived : {len(live - arch)}"
      f"  ({sorted(live - arch)})")
print()

top = [f for f in arch if "/" not in f]
print(f"top-level archived files: {len(top)}")
print(f"  checkpoints (.pt)     : {sum(1 for f in top if f.endswith('.pt'))}")
print(f"  metric sidecars (json): {sum(1 for f in top if f.endswith('_metrics.json'))}")

rem_pt = [f for f in removed if f.endswith(".pt")]
rem_meta = [f for f in removed if f.endswith("_metrics.json")]
print()
print(f"removed checkpoints     : {len(rem_pt)}")
print(f"removed metric sidecars : {len(rem_meta)}")
live_pt = [f for f in live if f.endswith(".pt")]
print(f"retained checkpoints    : {len(live_pt)}  -> {live_pt}")
