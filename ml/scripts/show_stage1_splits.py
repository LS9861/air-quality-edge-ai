"""Show which files the stage-1 seed sweep actually used as val/test.

Why: the sweep's failing seeds (best_ep=1/2/12) look like an early-stopping
artefact rather than a model limit. The bimodal `good` class (good_1/2/3 sit at
n03 156-236, good_4/5/6/7 at 312-410) means a 1-file val draw can be entirely
from the opposite mode to training, in which case val loss bottoms out at once.

This prints the split for each seed so that claim can be checked, not assumed.

Run:  PYTHONPATH=. python -m ml.scripts.show_stage1_splits --seeds 0 5
"""
from __future__ import annotations

import argparse

from ml.src.config import PipelineConfig
from ml.src.training.two_stage_data import build_two_stage_data


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    p.add_argument("--data-root", default="data/raw")
    args = p.parse_args()

    print(f"{'seed':>4}  {'val (early-stop)':<34} {'test':<34}")
    print("-" * 78)
    for seed in args.seeds:
        cfg = PipelineConfig(
            data_root=args.data_root,
            window_size=50,
            window_stride=50,
            split_mode="file",
            three_way=True,
            random_state=seed,
        ).resolve()
        ts = build_two_stage_data(cfg)
        s1 = ts.stage1
        val = ", ".join(s1.val_files)
        test = ", ".join(s1.test_files)
        print(f"{seed:>4}  {val:<34} {test:<34}")


if __name__ == "__main__":
    main()
