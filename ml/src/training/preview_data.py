"""Inspect what the model will actually be trained on, BEFORE training.

This is the "preprocessor" step made standalone. `cnn_train` runs the same code
inline, but here you can look at the tensors, the split and the per-channel
statistics without spending minutes on training - and without writing any
artifacts.

Use it after recording a new session to catch, cheaply:
  * a recording that is too short to produce windows;
  * a DEAD or near-constant sensor channel (only noise, wastes quantisation);
  * a channel with an extreme outlier (skews the normalisation for everyone);
  * two classes whose channel means are nearly identical - no model can
    separate those; the fix is data, not architecture;
  * train/test files bleeding into each other;
  * normalised values far outside [-4, +4].

Usage:
    python -m ml.src.training.preview_data --data-root data/raw --split-by-file
    python -m ml.src.training.preview_data --data-root data/dummy --stride 25
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

from ..config import PipelineConfig
from .cnn_dataset import build_cnn_data, channel_report, class_separability, describe


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Preview the CNN's preprocessed training data (no training)."
    )
    p.add_argument("--data-root", default=None, help="Folder: <root>/<label>/*.csv")
    p.add_argument("--window-size", type=int, default=None, help="Timesteps per window")
    p.add_argument("--stride", type=int, default=None, help="Window step")
    p.add_argument("--test-size", type=float, default=None, help="Fraction held out")
    p.add_argument("--split-by-file", action="store_true",
                   help="Honest evaluation: hold out WHOLE recordings (needs >=2/class)")
    p.add_argument("--guard-rows", type=int, default=None,
                   help="Rows trimmed from each recording edge (file split only)")
    p.add_argument("--sample", type=int, default=0,
                   help="Also print the first N normalised values of window 0")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    repo_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..")
    )
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    args = parse_args(argv)

    cfg = PipelineConfig()
    if args.data_root:
        cfg.data_root = args.data_root
    if args.window_size is not None:
        cfg.window_size = args.window_size
    if args.stride is not None:
        cfg.window_stride = args.stride
    if args.test_size is not None:
        cfg.test_size = args.test_size
    if args.split_by_file:
        cfg.split_mode = "file"
    if args.guard_rows is not None:
        cfg.guard_rows = args.guard_rows
    cfg.resolve()

    print("=" * 66)
    print(" PREPROCESSING PREVIEW")
    print("=" * 66)
    print(f"data root  : {cfg.data_root}")
    print(f"window     : {cfg.window_size}   stride: {cfg.window_stride}   "
          f"guard: {cfg.guard_rows}")
    print(f"split mode : {cfg.split_mode}   test size: {cfg.test_size}")
    print()

    try:
        data = build_cnn_data(cfg)
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 1

    print("-" * 66)
    print(" SPLIT & SHAPE")
    print("-" * 66)
    print(describe(data))
    n_train_files = len(data.train_files)
    n_test_files = len(data.test_files)
    both = set(data.train_files) & set(data.test_files)
    print(f"files: {n_train_files} train / {n_test_files} test")
    if both:
        print(f"LEAK: these files appear on BOTH sides: {sorted(both)}")
    elif data.split_mode == "file":
        print("No file on both sides - split is clean.")
    if cfg.split_mode == "window":
        print("NOTE: window split - the same recording feeds both sides.")

    print()
    print("-" * 66)
    print(" PER-CHANNEL STATISTICS (raw scale, train windows)")
    print("-" * 66)
    print(channel_report(data))

    print()
    print("-" * 66)
    print(" CLASS SEPARABILITY (per-channel mean, raw scale)")
    print("-" * 66)
    print(class_separability(data))

    # For each class pair, report the BEST separating channel. Warning about
    # every weak channel is noise: what matters is whether ANY channel tells
    # the two classes apart.
    raw = data.X_train * data.std[None, :, None] + data.mean[None, :, None]
    means = []
    for i in range(data.n_classes):
        mask = data.y_train == i
        means.append(raw[mask].mean(axis=(0, 2)) if mask.any() else None)
    spans = np.array(data.std, dtype=float)

    print()
    print("-" * 66)
    print(" PAIRWISE SEPARABILITY (best channel, in units of its std)")
    print("-" * 66)
    for i in range(data.n_classes):
        for j in range(i + 1, data.n_classes):
            if means[i] is None or means[j] is None:
                continue
            sep = np.abs(means[i] - means[j]) / np.maximum(spans, 1e-9)
            best = int(sep.argmax())
            best_val = float(sep[best])
            pair = f"{data.class_names[i]} vs {data.class_names[j]}"
            if best_val < 0.5:
                verdict = "WEAK - hard to separate, check conditions"
            elif best_val < 1.5:
                verdict = "moderate"
            else:
                verdict = "strong"
            print(f"{pair:<26} {best_val:>6.2f} std on {data.feature_cols[best]:<12}"
                  f" {verdict}")

    if args.sample:
        n = min(args.sample, data.X_train.shape[2])
        print()
        print("-" * 66)
        print(f" SAMPLE: window 0, first {n} timestep(s), normalised")
        print("-" * 66)
        print(np.array2string(data.X_train[0, :, :n], precision=2,
                              suppress_small=True))

    print()
    print("=" * 66)
    print(" Preview only - nothing was written.")
    print("=" * 66)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
