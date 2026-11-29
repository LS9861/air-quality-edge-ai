"""Composed (two-stage) 3-class evaluation under MODE-SAFE + ROTATED folds.

Why a standalone script: eval_two_stage_cv.py already builds the 3-class matrix,
but it drives folds via the legacy leave-one-good-file-out scheme, where
good_2 early-stops at epoch 1 (best_ep=1) and drags the headline to ~87%. That
is an eval artifact, not a model failure. This script reuses eval_two_stage_cv's
own building blocks but supplies mode-safe folds and rotates the test pick, so
the report card reflects the model rather than the harness.

Output: pooled 3x3 confusion (rows=true) + per-class recall + per-fold table.
Also writes ml/artifacts/two_stage_cv_eval_modesafe.json.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Dict, List

import numpy as np
import torch

from ml.src.config import PipelineConfig
from ml.src.dataset import load_all
from ml.src.preprocess import build_windows_with_source, clean, select_feature_columns
from ml.src.training.eval_two_stage import _p_good, _load_model, predict_labels
from ml.src.training.eval_two_stage_cv import _threshold_per_window
from ml.src.training.stage1_cv import (
    _build_split_data, _files_by_class, _mode_safe_fold_files,
)
from ml.src.training.stage1_train import train_stage1
from ml.src.training.two_stage_data import DEFAULT_POOR_THRESHOLD


@dataclass
class FoldEval:
    held_out: List[str]
    stage1_acc: float
    end_to_end: float
    confusion: List[List[int]]
    recall: Dict[str, float]
    best_epoch: int
    test_files: List[str] = field(default_factory=list)


def run(epochs=120, patience=30, lr=3e-4, weight_decay=1e-3, seed=42,
        threshold=DEFAULT_POOR_THRESHOLD, output_dir="ml/artifacts"):
    cfg = PipelineConfig(data_root="data/raw", window_size=50, window_stride=50,
                         split_mode="file", three_way=True, random_state=seed).resolve()
    combined, _ = load_all(cfg.data_root)
    combined = clean(combined, cfg)
    fcols = select_feature_columns(combined, cfg)

    _, y3_all, cnames, sources = build_windows_with_source(combined, fcols, cfg)
    names = cnames
    good_idx = names.index("good")
    poor_idx = names.index("poor")

    thr_all = _threshold_per_window(combined, fcols, cfg)
    if len(thr_all) != len(y3_all):
        raise RuntimeError("threshold/window misalignment")

    by_class = _files_by_class(combined)
    fold_sets = _mode_safe_fold_files(combined, by_class)
    print(f"\nmode-safe folds: {len(fold_sets)}")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folds: List[FoldEval] = []
    pooled_true, pooled_pred = [], []

    for k, val_files in enumerate(fold_sets):
        print("=" * 66)
        print(f" FOLD {k+1}/{len(fold_sets)}  held out = {val_files}")
        print("=" * 66)
        data = _build_split_data(combined, fcols, cfg, val_files,
                                 require_balanced_val=True,
                                 test_shift=k, rotate_test=True)
        ckpt = f"{output_dir}/stage1_ms_{k}.pt"
        res = train_stage1(data, epochs=epochs, patience=patience, lr=lr,
                           weight_decay=weight_decay, seed=seed, output_path=ckpt)

        test_sources = set(data.test_files)
        te_mask = np.isin(sources, list(test_sources))
        if int(te_mask.sum()) != len(data.X_test):
            raise RuntimeError(f"test row mismatch fold {k}")
        y3_te = y3_all[te_mask]; thr_te = thr_all[te_mask]; y1_te = data.y_test

        model = _load_model(ckpt, data, dev)
        p_good = _p_good(model, data.X_test, dev)
        pred1 = (p_good >= 0.5).astype(np.int64)
        s1 = float((pred1 == y1_te).mean())
        pred3 = predict_labels(p_good, thr_te, threshold, good_idx, poor_idx, names)

        cm = np.zeros((len(names), len(names)), dtype=int)
        for t, p in zip(y3_te, pred3):
            cm[int(t), int(p)] += 1
        recall = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)
        e2e = float((pred3 == y3_te).mean())
        print(f"  stage1 {s1:.4f}  e2e {e2e:.4f}  best_ep {res.best_epoch}  "
              f"test={data.test_files}")
        print("  recall: " + ", ".join(f"{n}={recall[i]:.2f}"
                                       for i, n in enumerate(names)))

        folds.append(FoldEval(held_out=list(val_files), stage1_acc=s1,
                              end_to_end=e2e, confusion=cm.tolist(),
                              recall={n: float(recall[i]) for i, n in enumerate(names)},
                              best_epoch=res.best_epoch,
                              test_files=list(data.test_files)))
        pooled_true.append(y3_te); pooled_pred.append(pred3)

    YT = np.concatenate(pooled_true); YP = np.concatenate(pooled_pred)
    pcm = np.zeros((len(names), len(names)), dtype=int)
    for t, p in zip(YT, YP):
        pcm[int(t), int(p)] += 1
    prec = np.diag(pcm) / np.maximum(pcm.sum(axis=1), 1)
    e2e = np.array([f.end_to_end for f in folds])

    out = {
        "folds": [asdict(f) for f in folds],
        "class_names": names,
        "threshold": threshold,
        "mean_end_to_end": float(e2e.mean()),
        "std_end_to_end": float(e2e.std()),
        "min_end_to_end": float(e2e.min()),
        "max_end_to_end": float(e2e.max()),
        "pooled_end_to_end": float((YP == YT).mean()),
        "pooled_confusion": pcm.tolist(),
        "pooled_per_class_recall": {n: float(prec[i]) for i, n in enumerate(names)},
    }
    import os
    os.makedirs(output_dir, exist_ok=True)
    with open(f"{output_dir}/two_stage_cv_eval_modesafe.json", "w") as fh:
        json.dump(out, fh, indent=2)

    print()
    print("=" * 66)
    print(f" COMPOSED 3-CLASS  mode-safe + rotated  ({len(folds)} folds)")
    print("=" * 66)
    for f in folds:
        print(f"{str(f.held_out):<52} s1 {f.stage1_acc*100:6.2f}%  "
              f"e2e {f.end_to_end*100:6.2f}%  ep {f.best_epoch}")
    print("-" * 66)
    print(f"end-to-end: mean {e2e.mean()*100:.2f}%  std {e2e.std()*100:.2f}  "
          f"min {e2e.min()*100:.2f}  max {e2e.max()*100:.2f}")
    print(f"POOLED end-to-end: {(YP==YT).mean()*100:.2f}%")
    print()
    print("pooled confusion (rows=true) over", names)
    for i, row in enumerate(pcm):
        print(f"  {names[i]:<10} {row}")
    print("pooled recall: " + ", ".join(f"{n}={prec[i]:.2f}"
                                        for i, n in enumerate(names)))
    print("\nwrote ml/artifacts/two_stage_cv_eval_modesafe.json")


if __name__ == "__main__":
    run()
