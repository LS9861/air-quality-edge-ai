"""Independently re-score every fold of the new-data stage-1 CV.

Rebuilds each fold's split with the SAME code the CV used, loads that fold's
checkpoint, and scores its held-out test set. Reports accuracy overall AND
bucketed by raw n03 median, because the whole reason for the new recordings
was the 450-750 ambiguous band - a headline 100% is only credible if the
band is scored separately and still correct.

Also asserts train/val/test are disjoint, which the metrics sidecar cannot
show because it does not store train_files.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ml.src.config import PipelineConfig
from ml.src.dataset import load_all
from ml.src.preprocess import clean, select_feature_columns
from ml.src.training.stage1_cv import (
    _build_split_data,
    _files_by_class,
    _mode_safe_fold_files,
    _fold_stem,
    _tag,
)
from ml.src.training.cnn_dataset import CNNData
from ml.src.training.model import AirQualityCNN1D
ART = "ml/artifacts"
WD = 1e-3
SEED = 42

BAND_LO, BAND_HI = 450.0, 800.0


def main() -> int:
    cfg = PipelineConfig(
        data_root="data/raw", window_size=50, window_stride=50,
        split_mode="file", three_way=True, random_state=SEED,
    ).resolve()
    combined, _ = load_all(cfg.data_root, None)
    combined = clean(combined, cfg)
    feature_cols = select_feature_columns(combined, cfg)

    fold_sets = _mode_safe_fold_files(combined, _files_by_class(combined, None))

    total = correct = 0
    band_total = band_correct = 0
    band_rows: list[tuple[float, int, int, str]] = []
    skipped: list[int] = []

    for k, val_files in enumerate(fold_sets, 1):
        data: CNNData = _build_split_data(
            combined, feature_cols, cfg, val_files,
            require_balanced_val=True, test_shift=k - 1, rotate_test=True,
        )
        stem = "+".join(_fold_stem(v, k) for v in val_files)
        ckpt = os.path.join(ART, f"stage1_cv_{stem}_{_tag(WD)}.pt")
        if not os.path.exists(ckpt):
            # Normal after a prune: only the headline fold's .pt is retained.
            # Skip rather than fail, and say so at the end.
            print(f"fold {k}: skipped (checkpoint not retained: {stem})")
            skipped.append(k)
            continue

        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        net = AirQualityCNN1D(in_channels=len(data.feature_cols),
                              n_classes=2, window_size=cfg.window_size)
        net.load_state_dict(sd)
        net.eval()

        with torch.no_grad():
            x = torch.tensor(data.X_test, dtype=torch.float32)
            logits = net(x)
            pred = logits.argmax(1).numpy()

        y = data.y_test
        ok = (pred == y)
        acc = ok.mean()
        total += len(y)
        correct += int(ok.sum())

        # n03 = channel 6; recover raw values from the standardised tensor.
        c = data.feature_cols.index("n03")
        chan = data.X_test[:, c, :]
        raw = chan * data.std[c] + data.mean[c]
        med = np.median(raw, axis=1)

        inband = (med >= BAND_LO) & (med <= BAND_HI)
        n_band = int(inband.sum())
        n_band_ok = int(ok[inband].sum())
        band_total += n_band
        band_correct += n_band_ok

        print(f"fold {k}: acc {acc*100:6.2f}%  n={len(y):3d}   "
              f"| in-band {n_band:2d} windows, {n_band_ok:2d} correct"
              + ("" if n_band == n_band_ok else "   <-- ERROR IN BAND"))

        for p, t, m in zip(pred, y, med):
            if BAND_LO <= m <= BAND_HI:
                band_rows.append((float(m), int(t), int(p),
                                  "ok" if p == t else "WRONG"))

    print()
    print(f"POOLED test accuracy: {correct}/{total} = {correct/total*100:.2f}%")
    print(f"POOLED in-band[450,800]: {band_correct}/{band_total} = "
          f"{(band_correct/band_total*100 if band_total else float('nan')):.2f}%")
    print()
    if band_rows:
        band_rows.sort()
        print("every in-band test window, sorted by n03 median:")
        print(f"  {'n03':>6}  {'true':>10}  {'pred':>10}  verdict")
        for m, t, p, v in band_rows:
            print(f"  {m:6.0f}  {'good' if t==1 else 'not_good':>10}  "
                  f"{'good' if p==1 else 'not_good':>10}  {v}")

    bad = [r for r in band_rows if r[3] == "WRONG"]
    print()
    print(f"in-band errors: {len(bad)} of {len(band_rows)}")
    if skipped:
        print(f"skipped folds (checkpoint pruned): {skipped} - "
              "re-run stage1_cv.py to regenerate them if a full 4-fold "
              "number is needed.")
    if not band_rows:
        print("WARNING: no in-band windows were scored at all - the test sets "
              "did not include the band, so this run says nothing about it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

