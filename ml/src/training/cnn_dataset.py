"""Turn the repo's folder-per-label CSVs into PyTorch tensors + DataLoaders.

This is the CNN replacement for the sklearn path (`ml/src/preprocess.py` +
`ml/src/train.py`). It deliberately reuses the *existing* discovery, cleaning,
feature-selection and splitting code so both approaches stay honest and
comparable:

    dataset.load_all()        -> <label>/*.csv  -> one DataFrame
    preprocess.clean()        -> sentinel -> NaN, drop all-NaN columns
    preprocess.select_feature_columns()
    build_windows_with_source()  -> (X_flat, y, class_names, sources)
    split.split_by_file()     -> whole recordings held out  <- honest

The only new work here is reshaping the flat windows produced by
`build_windows_with_source` back into (channels, timesteps) tensors, because
that flat (n, window*features) representation is exactly what a CNN must undo:

    window:  [[f0t0, f1t0, ... f14t0],
              [f0t1, f1t1, ... f14t1],
              ... ]                      shape (window_size, n_features)
    CNN in:  (channels=n_features, timesteps=window_size)

Per-channel normalisation statistics are computed on TRAIN windows only and
saved to data/processed/train_mean.npy / train_std.npy, so the firmware can
apply the identical transform in C++ (see motor-health's main.cpp).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from ..config import PipelineConfig
from ..dataset import load_all
from ..preprocess import build_windows_with_source, clean, select_feature_columns
from ..split import split_by_file, split_by_file_three_way, split_random


@dataclass
class CNNData:
    """Everything the training loop and the export step need.

    With a three-way split, `X_test` is the untouched final test set and
    `X_val` is the early-stopping set. When `X_val` is empty the caller must
    disable early stopping (or fall back to using test, which is dishonest).
    """

    X_train: np.ndarray          # (n_train, channels, window_size) float32
    y_train: np.ndarray          # (n_train,) int64
    X_test: np.ndarray
    y_test: np.ndarray
    class_names: List[str]
    feature_cols: List[str]
    mean: np.ndarray             # (channels,) float32, from TRAIN windows
    std: np.ndarray              # (channels,) float32, from TRAIN windows
    split_mode: str
    X_val: Optional[np.ndarray] = None
    y_val: Optional[np.ndarray] = None
    val_files: List[str] = field(default_factory=list)
    train_files: List[str] = field(default_factory=list)
    test_files: List[str] = field(default_factory=list)
    unseen_test_windows: int = 0

    @property
    def n_channels(self) -> int:
        return int(self.X_train.shape[1])

    @property
    def window_size(self) -> int:
        return int(self.X_train.shape[2])

    @property
    def n_classes(self) -> int:
        return len(self.class_names)

    @property
    def has_val(self) -> bool:
        return self.X_val is not None and len(self.X_val) > 0


def _flat_to_channels(X_flat: np.ndarray, n_features: int,
                      window_size: int) -> np.ndarray:
    """(n, window*features) -> (n, features, window).

    `build_windows_with_source` flattens each window row-major, i.e. all
    features of timestep 0, then all features of timestep 1, ...
    so reshape to (n, window, features) then transpose the last two axes.
    """
    arr = X_flat.reshape(-1, window_size, n_features)
    return np.transpose(arr, (0, 2, 1)).astype(np.float32)


def build_cnn_data(
    cfg: PipelineConfig,
    return_sources: bool = False,
) -> CNNData | Tuple[CNNData, np.ndarray]:
    """Full pipeline: CSVs -> normalised (channels, timesteps) tensors.

    The train/test split follows `cfg.split_mode`:
      * "file"   -> `split_by_file` (whole recordings held out; honest).
      * "window" -> `split_random` (legacy; leaks, sanity checks only).
    """
    if cfg.window_size is None:
        raise ValueError(
            "The CNN needs a fixed window: set cfg.window_size (e.g. 50), not None."
        )
    window_size = int(cfg.window_size)

    combined, _labels = load_all(cfg.data_root, cfg.label_map)
    combined = clean(combined, cfg)
    feature_cols = select_feature_columns(combined, cfg)
    n_features = len(feature_cols)

    X_flat, y, class_names, sources = build_windows_with_source(
        combined, feature_cols, cfg
    )

    # ---- split (identical logic to the sklearn pipeline) ----
    val_idx = None
    val_files: List[str] = []

    if cfg.split_mode == "file":
        # Pre-empt the split's own error with one that names the thin classes.
        counts_per_class = {
            name: len(set(sources[y == i].tolist()))
            for i, name in enumerate(class_names)
        }
        thin = [name for name, n in counts_per_class.items() if n < 2]
        if thin:
            raise ValueError(
                "A file-level split needs >= 2 recordings per class; "
                f"these have only one: {thin} "
                f"(found {counts_per_class}). Collect more sessions "
                "(target 2-3 files/class) or drop --split-by-file for a "
                "leaky mechanics check."
            )

        if cfg.three_way:
            # Honest: val is separate from test, so early stopping cannot peek
            # at the data used for the final score.
            train_idx, val_idx, test_idx, info = split_by_file_three_way(
                y, sources, cfg.val_size, cfg.test_size, cfg.random_state
            )
            train_files = sorted(info["train"])
            val_files = sorted(info["val"])
            test_files = sorted(info["test"])
        else:
            train_idx, test_idx, info = split_by_file(
                y, sources, cfg.test_size, cfg.random_state
            )
            train_files = sorted(info["train"])
            test_files = sorted(info["test"])
    elif cfg.split_mode == "window":
        train_idx, test_idx = split_random(y, cfg.test_size, cfg.random_state)
        train_files = sorted(set(sources[train_idx].tolist()))
        test_files = sorted(set(sources[test_idx].tolist()))
    else:
        raise ValueError(f"Unknown split_mode '{cfg.split_mode}'. Use: file, window")

    X = _flat_to_channels(X_flat, n_features, window_size)

    X_train, y_train = X[train_idx], y[train_idx].astype(np.int64)
    X_test, y_test = X[test_idx], y[test_idx].astype(np.int64)
    X_val = y_val = None
    if val_idx is not None and len(val_idx):
        X_val, y_val = X[val_idx], y[val_idx].astype(np.int64)

    # ---- per-channel normalisation, statistics from TRAIN ONLY ----
    # axis=(0,2): average over samples and time, keep the channel axis -> (C,)
    mean = X_train.mean(axis=(0, 2)).astype(np.float32)
    std = X_train.std(axis=(0, 2)).astype(np.float32)
    std[std == 0] = 1.0  # constant channel -> don't divide by zero
    _norm = lambda a: ((a - mean[None, :, None]) / std[None, :, None]).astype(np.float32)
    X_train = _norm(X_train)
    X_test = _norm(X_test)
    if X_val is not None:
        X_val = _norm(X_val)

    train_counts = np.bincount(y_train, minlength=len(class_names))
    unseen = int((train_counts[y_test] == 0).sum())

    data = CNNData(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        class_names=class_names,
        feature_cols=feature_cols,
        mean=mean,
        std=std,
        split_mode=cfg.split_mode,
        X_val=X_val,
        y_val=y_val,
        val_files=val_files,
        train_files=train_files,
        test_files=test_files,
        unseen_test_windows=unseen,
    )
    if return_sources:
        return data, sources
    return data


def make_loaders(
    data: CNNData,
    batch_size: int = 32,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader]]:
    """Wrap the arrays in shuffled train / (val) / ordered test DataLoaders.

    Returns (train, test, val). `val` is None when the split has no validation
    files, in which case the caller must not early-stop on `test`.
    """
    g = torch.Generator()
    g.manual_seed(seed)

    train_ds = TensorDataset(
        torch.from_numpy(data.X_train), torch.from_numpy(data.y_train)
    )
    test_ds = TensorDataset(
        torch.from_numpy(data.X_test), torch.from_numpy(data.y_test)
    )
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, generator=g, drop_last=False
    )
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    val_loader = None
    if data.has_val:
        val_ds = TensorDataset(
            torch.from_numpy(data.X_val), torch.from_numpy(data.y_val)
        )
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader, val_loader


def channel_report(data: CNNData) -> str:
    """Per-channel diagnostics: the pre-flight check before training.

    Catches the failure modes that silently ruin a run:
      * a DEAD channel (std ~0 in the raw data) contributes only noise;
      * a channel whose normalised values blow far outside +/-4, usually a
        single outlier sensor reading;
      * a channel that is constant across all classes carries no signal, so
        the model learns nothing from it (and it wastes quantisation range).
    """
    # Undo normalisation to recover raw-scale statistics for the train split.
    raw_train = data.X_train * data.std[None, :, None] + data.mean[None, :, None]

    lines = [
        f"{'channel':<12} {'mean':>10} {'std':>10} {'min':>10} {'max':>10}"
        f" {'z-min':>8} {'z-max':>8}  flag"
    ]
    lines.append("-" * len(lines[0]))

    for c, name in enumerate(data.feature_cols):
        raw = raw_train[:, c, :]
        r_mean = float(raw.mean())
        r_std = float(raw.std())
        r_min = float(raw.min())
        r_max = float(raw.max())
        z = data.X_train[:, c, :]
        z_min, z_max = float(z.min()), float(z.max())

        flags = []
        if r_std < 1e-6:
            flags.append("DEAD(std=0)")
        elif r_std < 1e-3:
            flags.append("near-constant")
        if z_max > 4.0 or z_min < -4.0:
            flags.append("outlier")
        flag = ",".join(flags) if flags else "ok"

        lines.append(
            f"{name:<12} {r_mean:>10.3f} {r_std:>10.3f} {r_min:>10.3f} "
            f"{r_max:>10.3f} {z_min:>8.2f} {z_max:>8.2f}  {flag}"
        )

    dead = [n for n, s in zip(data.feature_cols, data.std) if s < 1e-6]
    if dead:
        lines.append("")
        lines.append(
            f"NOTE: {len(dead)} channel(s) had zero variance in TRAIN "
            f"{dead} - std clamped to 1.0, they carry no signal."
        )
    return "\n".join(lines)


def class_separability(data: CNNData) -> str:
    """Mean of each channel per class, on the raw scale.

    If two classes have near-identical channel means, no amount of training
    will separate them - that is a data problem, not a model problem.
    """
    raw_train = data.X_train * data.std[None, :, None] + data.mean[None, :, None]
    header = f"{'class':<12} " + " ".join(
        f"{n[:9]:>9}" for n in data.feature_cols
    )
    lines = [header, "-" * len(header)]
    for i, name in enumerate(data.class_names):
        mask = data.y_train == i
        if not mask.any():
            lines.append(f"{name:<12} (no training windows)")
            continue
        means = raw_train[mask].mean(axis=(0, 2))
        lines.append(f"{name:<12} " + " ".join(f"{m:>9.3f}" for m in means))
    return "\n".join(lines)


def describe(data: CNNData) -> str:
    """Human-readable summary, safe to print from any entry point."""
    lines = [
        f"Classes ({data.n_classes}): {data.class_names}",
        f"Channels ({data.n_channels}): {data.feature_cols}",
        f"Window: {data.window_size} timesteps",
        f"Split mode: {data.split_mode}",
        f"X_train {tuple(data.X_train.shape)}   X_test {tuple(data.X_test.shape)}",
        f"  train files: {data.train_files}",
    ]
    if data.has_val:
        lines.append(f"X_val   {tuple(data.X_val.shape)}")
        lines.append(f"  val   files: {data.val_files}")
    lines.append(f"  test  files: {data.test_files}")
    per_class = {
        name: int((data.y_train == i).sum()) for i, name in enumerate(data.class_names)
    }
    lines.append(f"Train windows per class: {per_class}")
    if data.unseen_test_windows:
        lines.append(
            f"WARNING: {data.unseen_test_windows} test windows have no training "
            "examples of their class."
        )
    return "\n".join(lines)
