"""Two-stage, evaluate every held-out `good` file in turn, then aggregate.

Why this and not a single eval_two_stage run
-------------------------------------------
One stage-1 checkpoint evaluated on one test draw gave a perfect 100% end-to-end
score. That is the same seed lottery that produced 80% +/- 21% across the earlier
sweep: one fold's model, one test set, one number. Reporting it as the system's
accuracy would repeat the mistake this whole redesign was meant to fix.






So: for each `good` file, train stage 1 holding THAT file out (it becomes the
early-stopping set, which is never scored), then score the composed two-stage
classifier on a test set of one moderate and one poor recording that the model
also never saw. The spread over the 7 folds says how much of the result depends
on which file you happen to hold out.

This is the honest headline for the two-stage design, and it is what the
79.23% 3-class baseline should be compared against.

Run:
    PYTHONPATH=. python -m ml.src.training.eval_two_stage_cv
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import numpy as np
import torch

from ..config import PipelineConfig
from ..dataset import load_all
from ..preprocess import build_windows_with_source, clean, select_feature_columns
from .eval_two_stage import _p_good, _load_model, predict_labels
from .stage1_cv import _build_split_data, _good_files
from .stage1_train import train_stage1
from .two_stage_data import DEFAULT_POOR_THRESHOLD


@dataclass
class FoldEval:
    val_file: str
    stage1_acc: float
    end_to_end: float
    confusion: List[List[int]]
    per_class_recall: Dict[str, float]
    best_epoch: int
    test_files: List[str] = field(default_factory=list)


@dataclass
class CVEval:
    folds: List[FoldEval]
    class_names: List[str]
    threshold: float
    mean_end_to_end: float
    std_end_to_end: float
    min_end_to_end: float
    max_end_to_end: float
    pooled_end_to_end: float
    pooled_confusion: List[List[int]]
    pooled_per_class_recall: Dict[str, float]
    mean_stage1_acc: float
    baseline: float


def _threshold_per_window(
    combined, feature_cols: List[str], cfg: PipelineConfig
) -> np.ndarray:
    """Raw per-window median of the stage-2 channel, in window order.

    Re-uses `_raw_channel_per_window` so the alignment logic (which must mirror
    `build_windows_with_source` exactly) lives in one place instead of being
    reimplemented here and drifting.
    """
    from .two_stage_data import _raw_channel_per_window

    return _raw_channel_per_window(combined, feature_cols, cfg, "n03")


def _class_names(combined, cfg) -> List[str]:
    return sorted(combined["label"].unique().tolist())


def run(
    data_root: str = "data/raw",
    epochs: int = 120,
    patience: int = 30,
    lr: float = 3e-4,
    weight_decay: float = 1e-3,
    seed: int = 42,
    threshold: float = DEFAULT_POOR_THRESHOLD,
    baseline: float = 0.7923,
    output_dir: str = "ml/artifacts",
    device: Optional[str] = None,
) -> CVEval:
    cfg = PipelineConfig(
        data_root=data_root,
        window_size=50,
        window_stride=50,
        split_mode="file",
        three_way=True,
        random_state=seed,
    ).resolve()

    combined, _ = load_all(cfg.data_root)
    combined = clean(combined, cfg)
    feature_cols = select_feature_columns(combined, cfg)
    names = _class_names(combined, cfg)
    good_idx = names.index("good")
    poor_idx = names.index("poor")

    # Raw stage-2 values and 3-class labels, row-aligned with the window build
    # that _build_split_data performs internally.
    _, y3_all, cnames_bw, sources = build_windows_with_source(
        combined, feature_cols, cfg
    )
    assert cnames_bw == names, (cnames_bw, names)
    thr_all = _threshold_per_window(combined, feature_cols, cfg)
    if len(thr_all) != len(y3_all):
        raise RuntimeError(
            f"misalignment: {len(thr_all)} threshold values vs "
            f"{len(y3_all)} windows"
        )

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    fold_files = _good_files(cfg.data_root)
    folds: List[FoldEval] = []
    pooled_true: List[np.ndarray] = []
    pooled_pred: List[np.ndarray] = []

    for k, val_file in enumerate(fold_files, 1):
        print("=" * 66)
        print(f" FOLD {k}/{len(fold_files)}   held out = {val_file}")
        print("=" * 66)
        data = _build_split_data(combined, feature_cols, cfg, val_file)

        ckpt = os.path.join(output_dir, f"stage1_eval_{val_file.split('_')[0]}"
                                        f"_{val_file.split('_')[1]}.pt")
        res = train_stage1(
            data, epochs=epochs, patience=patience, lr=lr,
            weight_decay=weight_decay, seed=seed, output_path=ckpt,
        )

        # Slice the raw arrays to this fold's test rows. _build_split_data
        # selects rows by explicit index; recover them by re-deriving the same
        # selection from the sources array it returned.
        test_sources = set(data.test_files)
        # Both val-file windows and the per-class test pick are in test only if
        # their source is in test_files; the val file is NOT in test.
        te_mask = np.isin(sources, list(test_sources)) & (sources != "")
        te_mask &= ~np.isin(sources, [val_file])
        # Recompute exactly: the fold's test rows are those whose source is a
        # test file, and the val file is excluded by construction.
        te_mask = np.isin(sources, list(test_sources))
        X_te = data.X_test
        if int(te_mask.sum()) != len(X_te):
            raise RuntimeError(
                f"test row mismatch on fold {k}: {int(te_mask.sum())} by source "
                f"vs {len(X_te)} in the tensor"
            )

        y3_te = y3_all[te_mask]
        thr_te = thr_all[te_mask]
        y1_te = data.y_test

        model = _load_model(ckpt, data, dev)
        p_good = _p_good(model, X_te, dev)

        pred1 = (p_good >= 0.5).astype(np.int64)
        s1_acc = float((pred1 == y1_te).mean())

        pred3 = predict_labels(
            p_good, thr_te, threshold, good_idx, poor_idx, names
        )
        cm = np.zeros((len(names), len(names)), dtype=int)
        for t, p in zip(y3_te, pred3):
            cm[int(t), int(p)] += 1
        recall = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)
        e2e = float((pred3 == y3_te).mean())

        print(f"  stage1 {s1_acc:.4f}   end-to-end {e2e:.4f}   "
              f"best_ep {res.best_epoch}")
        print(f"  recall: " + ", ".join(
            f"{n}={recall[i]:.2f}" for i, n in enumerate(names)
        ))

        folds.append(
            FoldEval(
                val_file=val_file,
                stage1_acc=s1_acc,
                end_to_end=e2e,
                confusion=cm.tolist(),
                per_class_recall={
                    n: float(recall[i]) for i, n in enumerate(names)
                },
                best_epoch=res.best_epoch,
                test_files=list(data.test_files),
            )
        )
        pooled_true.append(y3_te)
        pooled_pred.append(pred3)

    e2e = np.array([f.end_to_end for f in folds])
    s1 = np.array([f.stage1_acc for f in folds])

    YT = np.concatenate(pooled_true)
    YP = np.concatenate(pooled_pred)
    pcm = np.zeros((len(names), len(names)), dtype=int)
    for t, p in zip(YT, YP):
        pcm[int(t), int(p)] += 1
    prec = np.diag(pcm) / np.maximum(pcm.sum(axis=1), 1)

    out = CVEval(
        folds=folds,
        class_names=names,
        threshold=threshold,
        mean_end_to_end=float(e2e.mean()),
        std_end_to_end=float(e2e.std()),
        min_end_to_end=float(e2e.min()),
        max_end_to_end=float(e2e.max()),
        # Pooled: all folds' test windows in one confusion matrix. This is the
        # number to quote - it weights by windows, not by fold, and the small
        # folds otherwise each count equally.
        pooled_end_to_end=float((YP == YT).mean()),
        pooled_confusion=pcm.tolist(),
        pooled_per_class_recall={
            n: float(prec[i]) for i, n in enumerate(names)
        },
        mean_stage1_acc=float(s1.mean()),
        baseline=baseline,
    )

    path = os.path.join(output_dir, "two_stage_cv_eval.json")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(asdict(out), fh, indent=2)
    print(f"\nwrote {path}")
    return out


def _print(res: CVEval) -> None:
    print()
    print("=" * 66)
    print(f" TWO-STAGE  leave-one-file-out  ({len(res.folds)} folds)")
    print("=" * 66)
    print(f"{'held out':<34} {'stage1':>8} {'e2e':>8} {'ep':>5}")
    print("-" * 66)
    for f in res.folds:
        print(f"{f.val_file:<34} {f.stage1_acc * 100:7.2f}% "
              f"{f.end_to_end * 100:7.2f}% {f.best_epoch:5d}")
    print("-" * 66)
    print(f"end-to-end per fold : mean {res.mean_end_to_end * 100:.2f}%  "
          f"std {res.std_end_to_end * 100:.2f}  "
          f"min {res.min_end_to_end * 100:.2f}  "
          f"max {res.max_end_to_end * 100:.2f}")
    print(f"end-to-end POOLED   : {res.pooled_end_to_end * 100:.2f}%")
    d = (res.pooled_end_to_end - res.baseline) * 100
    print(f"3-class baseline    : {res.baseline * 100:.2f}%   delta {d:+.2f} pts")
    print()
    print(f"pooled confusion (rows=true) over {res.class_names}:")
    for i, row in enumerate(res.pooled_confusion):
        print(f"  {res.class_names[i]:<10} {row}")
    print("pooled per-class recall: " + ", ".join(
        f"{k}={v:.2f}" for k, v in res.pooled_per_class_recall.items()
    ))


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Leave-one-file-out evaluation of the composed two-stage model."
    )
    ap.add_argument("--data-root", default="data/raw")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threshold", type=float, default=DEFAULT_POOR_THRESHOLD)
    ap.add_argument("--baseline", type=float, default=0.7923)
    ap.add_argument("--output-dir", default="ml/artifacts")
    a = ap.parse_args(argv)

    res = run(
        data_root=a.data_root, epochs=a.epochs, patience=a.patience, lr=a.lr,
        weight_decay=a.weight_decay, seed=a.seed, threshold=a.threshold,
        baseline=a.baseline, output_dir=a.output_dir,
    )
    _print(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
