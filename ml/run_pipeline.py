"""End-to-end generic ML pipeline.

Steps:
  1. Discover data (each sub-folder of data_root = a label)
  2. Print a summary table (files + rows per label)
  3. Preprocess (clean -> auto numeric features -> sliding windows)
  4. Train + evaluate
  5. Save model + print report

Works on ANY dataset laid out as  <data_root>/<label>/*.csv.

Usage:
    python ml/run_pipeline.py --data-root data/dummy
    python ml/run_pipeline.py --data-root data/raw --window-size 50 --stride 25
    python ml/run_pipeline.py --data-root data/dummy --model logistic_regression
"""
from __future__ import annotations

import argparse
import sys
import os

# Allow running as a script: make repo root importable and use package imports.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from ml.src.config import PipelineConfig
from ml.src.dataset import discover, load_all
from ml.src.preprocess import (
    select_feature_columns,
    clean,
    build_windows_with_source,
)
from ml.src.train import train


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generic ML pipeline (data-agnostic).")
    p.add_argument("--data-root", default=None, help="Folder: <root>/<label>/*.csv")
    p.add_argument("--output-dir", default=None, help="Where to write model artifacts")
    p.add_argument("--window-size", type=int, default=None, help="Rows per window (0 = whole file)")
    p.add_argument("--stride", type=int, default=None, help="Window step")
    p.add_argument("--model", default=None, help="random_forest | logistic_regression | svm")
    p.add_argument("--test-size", type=float, default=None, help="Fraction for test split")
    p.add_argument(
        "--split-by-file",
        action="store_true",
        help="Honest evaluation: hold out WHOLE recordings instead of random "
             "windows. Requires >=2 files per class.",
    )
    p.add_argument(
        "--guard-rows",
        type=int,
        default=None,
        help="With --split-by-file: rows trimmed from the start/end of every "
             "recording, to avoid boundary bleed between adjacent sessions.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = PipelineConfig()
    if args.data_root:
        cfg.data_root = args.data_root
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.window_size is not None:
        cfg.window_size = None if args.window_size == 0 else args.window_size
    if args.stride is not None:
        cfg.window_stride = args.stride
    if args.model:
        cfg.model_type = args.model
    if args.test_size is not None:
        cfg.test_size = args.test_size
    if args.split_by_file:
        cfg.split_mode = "file"
    if args.guard_rows is not None:
        cfg.guard_rows = args.guard_rows
    cfg.resolve()

    print("=" * 60)
    print(" STEP 1/4  Discovering data")
    print("=" * 60)
    summary = discover(cfg.data_root)
    print(summary.to_table())
    print()

    if summary.total_files == 0:
        print("ERROR: no CSV files found. Generate dummy data first:")
        print("  python -m ml.src.make_dummy_data --out data/dummy")
        return 1

    print("=" * 60)
    print(" STEP 2/4  Preprocessing")
    print("=" * 60)
    combined, labels = load_all(cfg.data_root, cfg.label_map)
    combined = clean(combined, cfg)
    feature_cols = select_feature_columns(combined, cfg)
    print(f"Classes ({len(labels)}): {labels}")
    print(f"Feature columns ({len(feature_cols)}): {feature_cols}")
    print(f"Window size: {cfg.window_size}  stride: {cfg.window_stride}")
    print(f"Split mode: {cfg.split_mode}")

    # ---- Honesty guardrails: warn when the requested setup can't be trusted ----
    files_per_label = {lbl: summary.per_label[lbl].files for lbl in summary.labels}
    thin = [lbl for lbl, n in files_per_label.items() if n < 2]
    if cfg.split_mode == "file":
        if thin:
            print()
            print("ERROR: --split-by-file needs >=2 recordings per class;")
            print(f"       these classes have only one: {thin}")
            print("       Collect more sessions (target 2-3 files/class).")
            return 1
        print()
        print("NOTE: file-level split - test recordings are never seen in training.")
        if cfg.guard_rows:
            print(f"      Boundary guard: {cfg.guard_rows} rows trimmed per file edge.")
        print(f"      With {summary.total_files} files ({files_per_label}) expect a")
        print("      coarse estimate: each held-out file is a whole session.")
    if cfg.split_mode == "window":
        print()
        print("WARNING: window-level split is NOT an honest accuracy estimate.")
        if thin:
            print(f"         Class(es) with a single file: {thin}")
            print("         Train & test windows come from the SAME recording(s),")
            print("         so leakage inflates accuracy. Use --split-by-file once")
            print("         you have 2+ files per class.")
    print()

    X, y, class_names, sources = build_windows_with_source(
        combined, feature_cols, cfg
    )
    print(f"Built {X.shape[0]} windows, each {X.shape[1]} features")
    per_class = {name: int((y == i).sum()) for i, name in enumerate(class_names)}
    print(f"Windows per class: {per_class}")
    print()

    print("=" * 60)
    print(" STEP 3/4  Training")
    print("=" * 60)
    result = train(X, y, class_names, feature_cols, cfg, sources=sources)
    print(f"Model: {cfg.model_type}  -> {result.model_path}")
    print(f"Total windows: {result.n_samples}  Features/sample: {result.n_features}")
    print(f"Split: {result.n_train} train / {result.n_test} test windows")
    print(f"  train files: {result.train_files}")
    print(f"  test  files: {result.test_files}")
    print()

    print("=" * 60)
    print(" STEP 4/4  Evaluation")
    print("=" * 60)
    print(f"Accuracy: {result.accuracy:.4f}")
    print("Per-class recall: " + ", ".join(
        f"{k}={v:.2f}" for k, v in result.per_class_recall.items()
    ))
    if result.unseen_test_windows:
        print(
            f"WARNING: {result.unseen_test_windows} test windows belong to a class "
            "with NO training examples - accuracy is not meaningful."
        )
    if result.split_mode == "window":
        print("NOTE: window-level split - expect inflated accuracy (see warning above).")
    print()
    print("Classification report:")
    print(result.report)
    print("Confusion matrix (rows=true, cols=pred):")
    print(f"  labels: {result.class_names}")
    print(result.confusion)
    print()
    print("Pipeline complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

