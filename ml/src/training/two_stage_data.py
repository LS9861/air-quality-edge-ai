"""Two-stage data builder: stage 1 is a CNN (good vs not-good), stage 2 is a
threshold on a raw channel (moderate vs poor).

Why this exists
---------------
The 3-class softmax collapses on some seeds with `good` recall at exactly 0.00
while `moderate`/`poor` sit at ~1.00 (see PROGRESS.md). The measured ranges say
why: good<->moderate is a narrow, overlapping boundary (good p95 448 vs
moderate p05 675) while moderate<->poor is a clean 8.6x gap. Asking one small
network to solve both leaves the hard boundary placed by initialisation.

So we only ask the network the hard question, and answer the easy one exactly:

    window -> STAGE 1 CNN -> P(good) >= 0.5 -> "good"
                              |
                              +-- else -> median(raw n03 over window)
                                             <  THRESH  -> "moderate"
                                             >= THRESH  -> "poor"

This module provides the DATA side of that. It reuses `build_cnn_data` (so the
split, cleaning, feature selection and normalisation are identical to the
3-class path) and then relabels to binary plus supplies the raw threshold
channel per window.

Nothing here trains anything - see `stage1_train.py` and `eval_two_stage.py`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

from ..config import PipelineConfig
from ..dataset import load_all
from ..preprocess import build_windows_with_source, clean, select_feature_columns
from ..split import split_by_file_three_way
from .cnn_dataset import CNNData, build_cnn_data, describe

# Measured on all recordings (class_ranges): moderate p95 3276, poor p05 5797.
# 4537 is the midpoint of the empty gap between them.
DEFAULT_POOR_THRESHOLD = 4537.0

# Channel the stage-2 threshold is applied to.
THRESHOLD_CHANNEL = "n03"


@dataclass
class TwoStageData:
    """Stage-1 tensors plus the raw quantities stage 2 needs."""

    # Stage 1: binary. y=1 means "good", y=0 means "not-good".
    stage1: CNNData

    # Raw per-window medians of THRESHOLD_CHANNEL, aligned row-for-row with
    # stage1.X_train / X_test / X_val.
    thr_train: np.ndarray
    thr_test: np.ndarray
    thr_val: Optional[np.ndarray]

    # Original 3-class label per window, aligned the same way. Needed to build
    # the final 3-class confusion matrix.
    y3_train: np.ndarray
    y3_test: np.ndarray
    y3_val: Optional[np.ndarray]

    class_names: List[str]           # the original 3 names, model order
    good_class_index: int
    poor_class_index: int
    threshold: float

    def describe(self) -> str:
        lines = [
            "=" * 64,
            " TWO-STAGE DATA   stage 1 = CNN good/not-good",
            "                   stage 2 = raw-threshold moderate/poor",
            "=" * 64,
            describe(self.stage1),
            "",
            f"threshold channel : {THRESHOLD_CHANNEL}",
            f"poor cutoff       : {self.threshold:.0f}",
            f"good class index  : {self.good_class_index}",
        ]
        counts = {
            n: int((self.y3_train == i).sum())
            for i, n in enumerate(self.class_names)
        }
        lines.append(f"train windows by 3-class label: {counts}")

        # How stage 2 scores with NO learning at all, on train windows.
        not_good = self.y3_train != self.good_class_index
        mod = not_good & (self.y3_train != self.poor_class_index)
        poor = self.y3_train == self.poor_class_index
        ok = tot = 0
        if mod.any():
            ok += int((self.thr_train[mod] < self.threshold).sum())
            tot += int(mod.sum())
        if poor.any():
            ok += int((self.thr_train[poor] >= self.threshold).sum())
            tot += int(poor.sum())
        if tot:
            lines.append(
                f"stage-2 threshold alone on train: {ok / tot:.4f} ({ok}/{tot})"
            )
        return "\n".join(lines)


def _raw_channel_per_window(
    combined: pd.DataFrame,
    feature_cols: List[str],
    cfg: PipelineConfig,
    channel: str,
) -> np.ndarray:
    """Median of `channel` over each window, in build_windows_with_source order.

    This intentionally re-walks the *same* loop as build_windows_with_source
    (same groupby, same guard, same stride) instead of inverting the
    normalisation with X*std+mean. Inverting would break silently the moment
    the normalisation changes, and would quietly feed the threshold stage
    wrong numbers.
    """
    if channel not in combined.columns:
        raise ValueError(
            f"threshold channel {channel!r} not in columns "
            f"({list(combined.columns)[:8]}...)"
        )

    window_size = int(cfg.window_size)
    stride = int(cfg.window_stride or window_size or 1)
    guard = max(0, cfg.guard_rows) if cfg.split_mode == "file" else 0

    medians: List[float] = []
    # NOTE: groupby(sort=False) over (label, __source__) - this is the exact
    # iteration order build_windows_with_source uses. Do not "simplify" it to
    # per-file discovery order: label grouping comes first there.
    for (_label, _src), group in combined.groupby(["label", "__source__"], sort=False):
        group = group.reset_index(drop=True)

        vals = group[channel].to_numpy(dtype=np.float64)
        # Match the same imputation path so a NaN does not poison the median.
        if cfg.impute:
            col = group[channel]
            vals = col.fillna(col.median()).to_numpy(dtype=np.float64)
        vals = np.nan_to_num(vals, nan=0.0)

        if guard:
            if len(vals) <= 2 * guard:
                continue          # skipped in the original loop too
            vals = vals[guard:len(vals) - guard]

        n = len(vals)
        if window_size is None:
            medians.append(float(np.median(vals)))
            continue

        if n < window_size:
            pad = window_size - n
            vals = np.concatenate([vals, np.repeat(vals[-1:], pad)])
            n = window_size

        for start in range(0, n - window_size + 1, stride):
            medians.append(float(np.median(vals[start:start + window_size])))

    return np.asarray(medians, dtype=np.float32)


def build_two_stage_data(
    cfg: PipelineConfig,
    threshold: float = DEFAULT_POOR_THRESHOLD,
    channel: str = THRESHOLD_CHANNEL,
) -> TwoStageData:
    """Build stage-1 tensors (good vs not-good) plus stage-2 raw values.

    Uses the same seeded three-way file split as the 3-class path, so the
    result is directly comparable to the 79.2% +/- 14.3% baseline.
    """
    if cfg.split_mode != "file":
        raise ValueError(
            "Two-stage evaluation requires split_mode='file' / --split-by-file. "
            "A window split leaks across adjacent windows."
        )

    # 1. The canonical 3-class build (split, cleaning, normalisation).
    data = build_cnn_data(cfg)
    names = data.class_names
    if "good" not in names:
        raise ValueError(f"no 'good' class in {names}")
    if "poor" not in names:
        raise ValueError(f"no 'poor' class in {names}")
    good_idx = names.index("good")
    poor_idx = names.index("poor")

    # 2. Recompute the same windows + split, so we can attach raw values and
    #    the original 3-class labels to the rows build_cnn_data produced.
    combined, _ = load_all(cfg.data_root, cfg.label_map)
    combined = clean(combined, cfg)
    fcols = select_feature_columns(combined, cfg)
    if fcols != data.feature_cols:
        raise RuntimeError(
            "feature columns differ between the two builds - the pipeline is "
            f"not deterministic:\n  {fcols}\n  {data.feature_cols}"
        )

    _Xf, y3_all, _names, src = build_windows_with_source(combined, fcols, cfg)
    tr, va, te, info = split_by_file_three_way(
        y3_all, src, cfg.val_size, cfg.test_size, cfg.random_state
    )

    # 3. Guard: the recomputed split must be the one build_cnn_data used,
    #    otherwise thresholds would land on the wrong windows.
    if sorted(info["test"]) != sorted(data.test_files):
        raise RuntimeError(
            "split mismatch between build_cnn_data and this two-stage rebuild:\n"
            f"  cnn    test: {sorted(data.test_files)}\n"
            f"  staged test: {sorted(info['test'])}\n"
            "random_state diverged - do NOT trust this run."
        )
    if len(y3_all) != len(data.y_train) + len(data.y_test) + (
        len(data.y_val) if data.has_val else 0
    ):
        raise RuntimeError(
            f"window count mismatch: {len(y3_all)} built vs "
            f"{len(data.y_train)}+{len(data.y_test)} split"
        )

    # 4. Raw threshold channel, same order as y3_all.
    raw = _raw_channel_per_window(combined, fcols, cfg, channel)
    if len(raw) != len(y3_all):
        raise RuntimeError(
            f"threshold/window misalignment: {len(raw)} medians vs "
            f"{len(y3_all)} windows. The windowing loop in "
            "_raw_channel_per_window does not match build_windows_with_source."
        )

    to_binary = lambda y3: (y3 == good_idx).astype(np.int64)

    stage1 = CNNData(
        X_train=data.X_train,
        y_train=to_binary(y3_all[tr]),
        X_test=data.X_test,
        y_test=to_binary(y3_all[te]),
        class_names=["not_good", "good"],
        feature_cols=data.feature_cols,
        mean=data.mean,
        std=data.std,
        split_mode=data.split_mode,
        X_val=data.X_val,
        y_val=to_binary(y3_all[va]) if data.has_val else None,
        val_files=data.val_files,
        train_files=data.train_files,
        test_files=data.test_files,
        unseen_test_windows=0,
    )

    return TwoStageData(
        stage1=stage1,
        thr_train=raw[tr],
        thr_test=raw[te],
        thr_val=raw[va] if data.has_val else None,
        y3_train=y3_all[tr].astype(np.int64),
        y3_test=y3_all[te].astype(np.int64),
        y3_val=y3_all[va].astype(np.int64) if data.has_val else None,
        class_names=names,
        good_class_index=good_idx,
        poor_class_index=poor_idx,
        threshold=float(threshold),
    )


if __name__ == "__main__":
    import os
    import sys

    repo_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..")
    )
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    cfg = PipelineConfig(
        data_root="data/raw",
        output_dir="ml/artifacts",
        window_size=50,
        window_stride=50,
        split_mode="file",
        three_way=True,
    ).resolve()
    ts = build_two_stage_data(cfg)
    print(ts.describe())
