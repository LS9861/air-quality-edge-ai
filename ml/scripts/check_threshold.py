"""Inspect the stage-2 threshold on real data: per-class n03 medians + mismatches.

Run:  PYTHONPATH=. python -m ml.scripts.check_threshold
"""
from __future__ import annotations

import numpy as np

from ml.src.config import PipelineConfig
from ml.src.training.two_stage_data import build_two_stage_data


def main() -> None:
    cfg = PipelineConfig(
        data_root="data/raw",
        window_size=50,
        window_stride=50,
        split_mode="file",
        three_way=True,
    ).resolve()
    ts = build_two_stage_data(cfg)

    both = np.concatenate([ts.thr_train, ts.thr_test, ts.thr_val])
    y3 = np.concatenate([ts.y3_train, ts.y3_test, ts.y3_val])

    print("per-class per-window n03 median (all windows)")
    print(f"{'class':<10} {'n':>5} {'min':>7} {'p05':>7} {'med':>7} "
          f"{'p95':>7} {'max':>7}")
    for i, name in enumerate(ts.class_names):
        v = both[y3 == i]
        print(f"{name:<10} {len(v):>5} {v.min():>7.0f} "
              f"{np.percentile(v, 5):>7.0f} {np.median(v):>7.0f} "
              f"{np.percentile(v, 95):>7.0f} {v.max():>7.0f}")

    print()
    print(f"threshold = {ts.threshold:.0f}")
    for split, thr, yy in (
        ("train", ts.thr_train, ts.y3_train),
        ("val", ts.thr_val, ts.y3_val),
        ("test", ts.thr_test, ts.y3_test),
    ):
        if thr is None or yy is None:
            continue
        not_good = yy != ts.good_class_index
        mod = not_good & (yy != ts.poor_class_index)
        poor = yy == ts.poor_class_index
        mod_ok = int((thr[mod] < ts.threshold).sum())
        poor_ok = int((thr[poor] >= ts.threshold).sum())
        tot = int(mod.sum() + poor.sum())
        print(f"  {split:<6} stage2 acc = {(mod_ok + poor_ok) / max(tot, 1):.4f} "
              f"({mod_ok + poor_ok}/{tot})   mod {mod_ok}/{int(mod.sum())}  "
              f"poor {poor_ok}/{int(poor.sum())}")

        bad = not_good & (thr >= ts.threshold) & (yy != ts.poor_class_index)
        if bad.any():
            vals = np.sort(thr[bad])
            print(f"         moderate windows above cutoff: {int(bad.sum())} "
                  f"n03 -> {np.round(vals[:8]).astype(int)}")


if __name__ == "__main__":
    main()
