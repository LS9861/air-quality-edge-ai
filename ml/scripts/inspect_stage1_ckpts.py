"""Print the recorded split inside each stage-1 checkpoint.

Read-only. Answers one question: which `.pt` files exist, what fold each one
was trained on, and what test set it recorded -- so an export/verify step can
be pointed at a checkpoint whose split is actually self-consistent.
"""
from __future__ import annotations

import glob

import torch


def main() -> int:
    rows = []
    for p in sorted(glob.glob("ml/artifacts/stage1_*.pt")):
        c = torch.load(p, map_location="cpu", weights_only=False)
        if c.get("stage") != 1:
            print(f"{p}\n    (stage={c.get('stage')}, skipped)")
            continue
        rows.append(
            (
                p,
                c.get("val_files") or [],
                c.get("test_files") or [],
                c.get("class_names"),
                c.get("epoch", c.get("best_epoch")),
                c.get("test_acc", c.get("best_acc")),
            )
        )

    for p, val, test, cn, ep, acc in rows:
        print("=" * 70)
        print(p)
        print(f"  classes : {cn}")
        print(f"  epoch   : {ep}   acc: {acc}")
        print(f"  val     : {val}")
        print(f"  test    : {test}")

    print()
    print("=" * 70)
    print("SUMMARY (val -> test)")
    for p, val, test, cn, ep, acc in rows:
        v = val[0] if val else "-"
        t = ",".join(sorted(test)) if test else "-"
        print(f"  {p.split('/')[-1]:34s} val={v:32s} test=[{t}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
