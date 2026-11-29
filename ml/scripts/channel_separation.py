"""Measure whether any single channel separates the good_2/good_3 folds.

Why: leave-one-file-out CV has 2 of 7 folds stall at epoch 1 with `val_acc`
pegged at 0.674 from the first step - i.e. the plateau is where the model
starts, so early stopping never sees an improvement and the label "overfitting"
is wrong. Changing L2 (0.0 / 1e-3 / 1e-2) moved nothing: the same plateau, the
same epoch. What does fit is that in those two folds the standardised
`good`-vs-`not_good` separation is ~1 sigma, so the training `good` windows and
the training `not_good` windows overlap and the loss floor is at the prior.

This script checks that from the data rather than the loss curve: for the split
each fold actually trains on, compute the standardised separation of every
channel. A |Cohen's d| near 0 means the channel carries no information for that
file combination; a high d on some channel the model is failing to use means the
problem is the network, not the data.

Run:  PYTHONPATH=. python -m ml.scripts.channel_separation --val good_2
"""
from __future__ import annotations

import argparse

import numpy as np

from ml.src.config import PipelineConfig
from ml.src.dataset import load_all
from ml.src.preprocess import clean, select_feature_columns
from ml.src.training.stage1_cv import _build_split_data


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Standardised mean difference of two 1-D samples."""
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 0.0
    sa, sb = a.std(ddof=1), b.std(ddof=1)
    pooled = np.sqrt(((na - 1) * sa ** 2 + (nb - 1) * sb ** 2) / (na + nb - 2))
    if pooled < 1e-12:
        return 0.0
    return float((a.mean() - b.mean()) / pooled)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", required=True, help="substring of a good file")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    cfg = PipelineConfig(
        data_root="data/raw",
        window_size=50,
        window_stride=50,
        split_mode="file",
        three_way=True,
        random_state=a.seed,
    ).resolve()
    combined, _ = load_all(cfg.data_root)
    combined = clean(combined, cfg)
    fcols = select_feature_columns(combined, cfg)
    val_file = next(
        f for f in sorted(combined["__source__"].unique()) if a.val in f
    )
    data = _build_split_data(combined, fcols, cfg, val_file)

    print(f"fold val={val_file}")
    print(f"  train {len(data.y_train)} (good {int(data.y_train.sum())} / "
          f"not_good {int((data.y_train == 0).sum())}), "
          f"test {len(data.y_test)}")
    print()
    print(f"{'channel':<12} {'|d| train':>10} {'|d| test':>9}"
          f" {'good mean':>11} {'notgood mean':>13}")

    Xtr = data.X_train * data.std[None, :, None] + data.mean[None, :, None]
    Xte = data.X_test * data.std[None, :, None] + data.mean[None, :, None]

    rows = []
    for c, name in enumerate(data.feature_cols):
        # average over time per window, then compare the two classes
        tr = Xtr[:, c, :].mean(axis=1)
        te = Xte[:, c, :].mean(axis=1)
        d_tr = abs(cohens_d(tr[data.y_train == 1], tr[data.y_train == 0]))
        d_te = abs(cohens_d(te[data.y_test == 1], te[data.y_test == 0]))
        g = tr[data.y_train == 1].mean()
        ng = tr[data.y_train == 0].mean()
        rows.append((d_tr, d_te, name, g, ng))

    rows.sort(reverse=True)
    for d_tr, d_te, name, g, ng in rows:
        flag = "  <-- only usable channel" if d_tr >= 1.0 else ""
        print(f"{name:<12} {d_tr:>10.2f} {d_te:>9.2f} {g:>11.2f} {ng:>13.2f}{flag}")

    usable = [r[2] for r in rows if r[0] >= 1.0]
    print()
    print(f"channels with |d| >= 1.0 on TRAIN: {len(usable)}  {usable}")


if __name__ == "__main__":
    main()
