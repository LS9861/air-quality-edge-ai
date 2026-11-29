"""Leave-one-file-out cross-validation for stage 1 (good vs not-good).

Why this exists
---------------
A 10-seed sweep of stage 1 gave 80.05% +/- 21.16% - the mean did not move from
the 3-class baseline, but the *variance* is the story. Looking at what the sweep
actually did (ml/scripts/show_stage1_splits.py) shows the failure is not a model
limit:

    seed 4  val = good_1   (n03 ~165)   test = good_2, good_3 (~156, ~236)
            best_ep = 1     accuracy 46%
    seed 5  val = good_3   (n03 ~236)   test = good_2, good_5 (~156, ~408)
            best_ep = 2     accuracy 47%
    seed 1  val = good_2   (n03 ~156)   test = good_1, good_6 (~165, ~336)
            best_ep = 12    accuracy 54%

    seed 2  val = good_3   test = good_6, good_7      best_ep = 70   100%
    seed 9  val = good_6   test = good_4, good_7      best_ep = 101  100%

`good` is bimodal - good_1/2/3 sit at n03 156-236, good_4/5/6/7 at 312-410 - and
a one-file validation draw decides early stopping on a sample from ONE mode. If
that single file is unrepresentative, val loss reaches its floor within an epoch
or two and early stopping concludes "stop". The seed is therefore a lottery over
which single file got held out, not a measure of the model.

So: hold out each `good` file in turn, fix everything else, and average. That
turns "80% +/- 21% depending on luck" into one number with a known spread over
the files actually collected.

What is fixed and what varies
-----------------------------
DEFAULT (balanced folds) - each fold's validation set holds out ONE FILE PER
CLASS, so it contains both `good` and `not_good` windows:

    fold 1:  good_1, moderate_1, poor_1
    fold 2:  good_2, moderate_2, poor_2
    ...
    fold 5:  good_5, moderate_5, poor_5

and one test file per class is drawn (seeded, identical across folds) from what
remains, with everything else in train. Fold count is limited by the smallest
class (5 moderate / 5 poor files -> 5 folds); good_6 and good_7 are never held
out but always appear in training.

LEGACY (--no-balanced-folds) - hold out ONE `good` file and fix the test draw.
Kept for A/B comparison only. It has a fatal flaw for early stopping: the
validation set is then 100% `good`, so val_loss measures only "how confidently
does it say good" and is blind to the not_good half of the problem. That is
what produced best_epoch=1 with a frozen val_loss of 0.505 on two folds, and a
pooled not_good recall of 0.86.

Note this deliberately reuses `_build_split_data` rather than calling
`split_by_file_three_way`, because the point is to control the val files
directly instead of hoping a seed picks them.

Run:
    PYTHONPATH=. python -m ml.src.training.stage1_cv                  # balanced
    PYTHONPATH=. python -m ml.src.training.stage1_cv --no-balanced-folds  # old
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import numpy as np
import torch

from ..config import PipelineConfig
from ..dataset import load_all
from ..preprocess import build_windows_with_source, clean, select_feature_columns
from .cnn_dataset import CNNData
from .stage1_train import Stage1Result, train_stage1


@dataclass
class FoldResult:
    val_file: str
    accuracy: float
    good_recall: float
    not_good_recall: float
    best_epoch: int
    n_train: int
    n_test: int
    test_files: List[str] = field(default_factory=list)
    val_files: List[str] = field(default_factory=list)
    n_val_good: int = 0
    n_val_not_good: int = 0


@dataclass
class CVResult:
    folds: List[FoldResult]
    mean_accuracy: float
    std_accuracy: float
    min_accuracy: float
    max_accuracy: float
    mean_good_recall: float
    std_good_recall: float
    zero_good_recall_folds: int
    threshold: float
    seed: int


def _good_files(data_root: str, label_map: Optional[dict] = None) -> List[str]:
    """Every `good` recording that survives the min_rows filter, sorted."""
    combined, _ = load_all(data_root, label_map)
    files = sorted(combined.loc[combined["label"] == "good", "__source__"].unique())
    return [str(f) for f in files]


def _fold_stem(val_file: str, k: int) -> str:
    """Short, unique tag for a fold's checkpoint filename.

    Uses the recording's class+index prefix (`good_6_`) so a checkpoint always
    names the file it was validated on. Falls back to the fold number for files
    whose name does not follow the `<class>_<n>_<date>.csv` convention.
    """
    base = os.path.basename(val_file)
    parts = base.split("_")
    if len(parts) >= 2 and parts[0].isalpha():
        return f"{parts[0]}_{parts[1]}"
    return f"f{k}"


def _tag(weight_decay: float) -> str:
    """Filename-safe tag for non-default hyperparameters."""
    if weight_decay == 1e-3:
        return "wd3"
    return f"wd{weight_decay:g}".replace(".", "")


def _files_by_class(
    combined, label_map: Optional[dict] = None
) -> Dict[str, List[str]]:
    """Every recording that survives the min_rows filter, grouped by label."""
    out: Dict[str, List[str]] = {}
    for label in sorted(combined["label"].unique()):
        files = sorted(
            combined.loc[combined["label"] == label, "__source__"].unique()
        )
        if files:
            out[str(label)] = [str(f) for f in files]
    return out


def _balanced_fold_files(by_class: Dict[str, List[str]]) -> List[List[str]]:
    """Fold validation sets that contain every class.

    One file per class per fold, and every file is held out exactly once. The
    number of folds is therefore limited by the SMALLEST class (5 moderate and
    5 poor files -> 5 folds). File i of each class forms fold i.

    This replaces a hold-out of one `good` file, which made the validation set
    100% good and left early stopping blind to the not_good half of the problem.
    """
    classes = sorted(by_class)
    if len(classes) < 2:
        raise SystemExit("need at least two classes to build balanced folds")
    n_folds = min(len(by_class[c]) for c in classes)
    if n_folds < 1:
        raise SystemExit("a class has no recordings; cannot build folds")

    folds: List[List[str]] = []
    for i in range(n_folds):
        # Files beyond n_folds in a larger class still appear in training;
        # only the first n_folds of each class are ever held out.
        folds.append([by_class[c][i] for c in classes])
    return folds


def _good_n03_median(combined, fname: str) -> float:
    """Median raw n03 of one recording, or nan if it has no n03 column."""
    rows = combined.loc[combined["__source__"] == fname, "n03"]
    if rows.empty:
        return float("nan")
    return float(np.median(rows.astype(float).values))


def _split_good_clusters(
    combined, good_files: List[str], gap: float = 60.0
) -> tuple[List[str], List[str]]:
    """Partition `good` files into (low, high) n03 clusters.

    `good` is bimodal in raw n03 (measured decile means, ml/scripts/good_shape):

        good_1  165   good_2  174   good_3  236      <- low cluster
        good_6  337   good_7  325   good_5  409   good_4  411   <- high cluster

    The split point is found by maximising the gap between consecutive sorted
    medians, NOT hard-coded, so adding recordings later cannot silently
    mis-partition them. `gap` is only a sanity floor.
    """
    meds = sorted((_good_n03_median(combined, f), f) for f in good_files)
    meds = [(m, f) for m, f in meds if not np.isnan(m)]
    if len(meds) < 2:
        return [f for _, f in meds], []

    best_i, best_gap = 1, -1.0
    for i in range(1, len(meds)):
        g = meds[i][0] - meds[i - 1][0]
        if g > best_gap:
            best_gap, best_i = g, i

    low = [f for _, f in meds[:best_i]]
    high = [f for _, f in meds[best_i:]]
    if best_gap < gap:
        print(f"  WARNING: largest n03 gap between `good` files is only "
              f"{best_gap:.0f} (<{gap:.0f}); the class may be unimodal and "
              f"this partition meaningless")
    return low, high


def _mode_safe_fold_files(
    combined, by_class: Dict[str, List[str]]
) -> List[List[str]]:
    """Balanced folds that never starve a `good` mode.

    Each fold holds out one file per class, so validation has both classes. For
    `good` it holds out only from the HIGH cluster: every fold therefore keeps
    all low-cluster files in training.

    Why: with leave-one-out over all 7 `good` files, holding out `good_1` left
    the model training on a `good` set drawn almost entirely from the other mode
    and it called nothing good (fold 1: good recall 0.00, 65.7%). Since the low
    cluster has only 3 files, one of them must always stay in train.

    `moderate` and `poor` are not bimodal in the same way, so they rotate over
    all their files.
    """
    classes = sorted(by_class)
    low, high = _split_good_clusters(combined, by_class["good"])
    print(f"  `good` low cluster  ({len(low)}): {low}")
    print(f"  `good` high cluster ({len(high)}): {high}")
    if not high:
        raise SystemExit("could not find a high-n03 `good` cluster")

    n_folds = min([len(high)] + [len(by_class[c]) for c in classes if c != "good"])
    folds: List[List[str]] = []
    for i in range(n_folds):
        fold = [high[i % len(high)]]
        for c in classes:
            if c == "good":
                continue
            fold.append(by_class[c][i % len(by_class[c])])
        folds.append(fold)
    return folds


def _build_split_data(
    combined,
    feature_cols: List[str],
    cfg: PipelineConfig,
    val_files,
    require_balanced_val: bool = False,
    test_shift: int = 0,
    rotate_test: bool = False,
) -> CNNData:
    """Binary stage-1 tensors with `val_files` forced into the validation set.

    `val_files` may be a single filename or a list. Accepting a list is what
    makes balanced folds possible: holding out one `good` file alone gives a
    validation set that is 100% `good`, so early stopping can never see the
    not_good half of the problem (see the module docstring).

    `require_balanced_val` raises if the validation set ends up single-class.
    Off by default because older analysis scripts deliberately hold out one
    `good` file to inspect a specific fold; run_cv turns it ON, because that is
    where the blind early stopping actually did damage.

    Mirrors build_cnn_data's ordering exactly (same groupby, guard, stride,
    per-recording imputation), then splits by explicit file selection instead of
    a seeded draw, so the only thing that changes between folds is val_files.
    """
    if isinstance(val_files, str):
        val_files = [val_files]
    val_set = {str(v) for v in val_files}
    if not val_set:
        raise ValueError("val_files is empty")

    X_flat, y3, class_names, sources = build_windows_with_source(
        combined, feature_cols, cfg
    )
    good_idx = class_names.index("good")
    y = (y3 == good_idx).astype(np.int64)

    n_features = len(feature_cols)
    window_size = int(cfg.window_size)
    X = (
        X_flat.reshape(-1, window_size, n_features)
        .transpose(0, 2, 1)
        .astype(np.float32)
    )

    # --- explicit file split -------------------------------------------------
    is_val = np.isin(sources, list(val_set))
    val_idx = np.flatnonzero(is_val)
    pool = np.flatnonzero(~is_val)
    if len(val_idx) == 0:
        raise ValueError(f"val_files {sorted(val_set)!r} produced no windows")

    # One test file per class from the pool, chosen deterministically (seeded)
    # so the test set is identical across folds and folds are comparable.
    #
    # For `good`, only HIGH-cluster files are eligible when a high cluster
    # exists. The low cluster has 3 files and one must always remain in train
    # (see _mode_safe_fold_files); drawing a low-cluster test file would remove
    # it from training too and re-create the starvation being avoided.
    rng = np.random.default_rng(cfg.random_state)
    test_extra: List[int] = []
    for cls in np.unique(y3[pool]):
        cls_mask = pool[y3[pool] == cls]
        cls_src = sources[cls_mask]
        all_files = sorted(set(cls_src.tolist()))

        files = all_files
        if cls == good_idx and len(all_files) > 1:
            _, high = _split_good_clusters(combined, all_files)
            if high:
                files = high

        if len(all_files) < 2:
            # Only one file exists for this class - leave it in train.
            continue

        if rotate_test:
            # Rotate the pick by fold index so every fold tests DIFFERENT files.
            # A fixed seed made all folds share 2-3 of the same test files, so
            # four "independent" 100% results were one easy set scored four
            # times. Rotation makes the folds informative separately.
            pick = files[(test_shift + int(rng.integers(0, len(files)))) % len(files)]
        else:
            pick = files[int(rng.integers(0, len(files)))]
        test_extra.extend(cls_mask[cls_src == pick].tolist())

    test_idx = np.array(sorted(test_extra), dtype=int)
    train_idx = np.array(
        sorted(set(pool.tolist()) - set(test_idx.tolist())), dtype=int
    )

    # A validation set with only one class cannot produce a useful
    # early-stopping signal: CrossEntropy on a constant target responds only to
    # the overall scale of the logits, not to the decision. This check is the
    # whole reason this change exists, so it fails loudly rather than warns.
    val_labels = np.unique(y[val_idx])
    if require_balanced_val and len(val_labels) < 2:
        only = "good" if val_labels[0] == 1 else "not_good"
        raise ValueError(
            f"validation set is single-class ({only}) from "
            f"{sorted(val_set)}; early stopping would be blind. "
            f"Pass one file per class."
        )

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    # Normalisation from TRAIN windows only, exactly as in build_cnn_data.
    mean = X_train.mean(axis=(0, 2)).astype(np.float32)
    std = X_train.std(axis=(0, 2)).astype(np.float32)
    std[std == 0] = 1.0
    norm = lambda a: ((a - mean[None, :, None]) / std[None, :, None]).astype(
        np.float32
    )

    return CNNData(
        X_train=norm(X_train),
        y_train=y_train,
        X_test=norm(X_test),
        y_test=y_test,
        class_names=["not_good", "good"],
        feature_cols=feature_cols,
        mean=mean,
        std=std,
        split_mode="file",
        X_val=norm(X_val),
        y_val=y_val,
        val_files=sorted(val_set),
        train_files=sorted(set(sources[train_idx].tolist())),
        test_files=sorted(set(sources[test_idx].tolist())),
        unseen_test_windows=0,
    )


def run_cv(
    data_root: str = "data/raw",
    seed: int = 42,
    epochs: int = 120,
    patience: int = 30,
    lr: float = 3e-4,
    folds_good_only: bool = False,
    balanced_folds: bool = True,
    mode_safe_folds: bool = False,
    rotate_test: bool = False,
    weight_decay: float = 1e-3,
    output_path: str = "ml/artifacts/stage1_cv.pt",
    label_map: Optional[dict] = None,
) -> CVResult:
    cfg = PipelineConfig(
        data_root=data_root,
        window_size=50,
        window_stride=50,
        split_mode="file",
        three_way=True,
        random_state=seed,
    ).resolve()

    combined, _ = load_all(cfg.data_root, label_map)
    combined = clean(combined, cfg)
    feature_cols = select_feature_columns(combined, cfg)

    # Each entry is the VALIDATION FILE LIST for one fold.
    if mode_safe_folds:
        print("mode-safe balanced folds:")
        fold_sets = _mode_safe_fold_files(combined, _files_by_class(combined, label_map))
    elif balanced_folds:
        fold_sets = _balanced_fold_files(_files_by_class(combined, label_map))
    elif folds_good_only:
        fold_sets = [[f] for f in _good_files(cfg.data_root, label_map)]
    else:
        fold_sets = [
            [str(f)] for f in sorted(combined["__source__"].unique().tolist())
        ]
    if not fold_sets:
        raise SystemExit("no recordings found to hold out")

    if mode_safe_folds or balanced_folds:
        print(f"balanced folds: {len(fold_sets)} folds, "
              f"one file per class held out each")
        for i, fs in enumerate(fold_sets, 1):
            print(f"  fold {i}: {', '.join(fs)}")

    folds: List[FoldResult] = []
    for k, val_files in enumerate(fold_sets, 1):
        print("=" * 64)
        print(f" FOLD {k}/{len(fold_sets)}   val = {', '.join(val_files)}")
        print("=" * 64)
        data = _build_split_data(
            combined, feature_cols, cfg, val_files,
            require_balanced_val=balanced_folds or mode_safe_folds,
            test_shift=k - 1,
            rotate_test=rotate_test,
        )

        # Name the checkpoint after the held-out files, not the fold index: the
        # different fold lists differ in length, so fold numbers collide between
        # runs and a stale checkpoint is easy to mistake for a fresh one.
        stem = "+".join(_fold_stem(v, k) for v in val_files)

        fold_ckpt = os.path.join(
            os.path.dirname(os.path.abspath(output_path)),
            f"stage1_cv_{stem}_{_tag(weight_decay)}.pt",
        )
        res: Stage1Result = train_stage1(
            data,
            epochs=epochs,
            patience=patience,
            lr=lr,
            seed=seed,
            weight_decay=weight_decay,
            output_path=fold_ckpt,
        )
        print(
            f"  fold {k}: acc {res.accuracy:.4f}  "
            f"good={res.per_class_recall['good']:.2f}  "
            f"not_good={res.per_class_recall['not_good']:.2f}  "
            f"best_ep={res.best_epoch}  test={data.test_files}"
        )
        folds.append(
            FoldResult(
                val_file=", ".join(val_files),
                accuracy=res.accuracy,
                good_recall=res.per_class_recall["good"],
                not_good_recall=res.per_class_recall["not_good"],
                best_epoch=res.best_epoch,
                n_train=int(len(data.y_train)),
                n_test=int(len(data.y_test)),
                test_files=list(data.test_files),
                val_files=list(val_files),
                n_val_good=int((data.y_val == 1).sum()),
                n_val_not_good=int((data.y_val == 0).sum()),
            )
        )

    acc = np.array([f.accuracy for f in folds])
    good = np.array([f.good_recall for f in folds])
    cv = CVResult(
        folds=folds,
        mean_accuracy=float(acc.mean()),
        std_accuracy=float(acc.std()),
        min_accuracy=float(acc.min()),
        max_accuracy=float(acc.max()),
        mean_good_recall=float(good.mean()),
        std_good_recall=float(good.std()),
        zero_good_recall_folds=int((good <= 0.05).sum()),
        threshold=0.0,
        seed=seed,
    )

    metrics_path = os.path.splitext(output_path)[0] + "_metrics.json"
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    with open(metrics_path, "w") as fh:
        json.dump(asdict(cv), fh, indent=2)
    print(f"\nwrote {metrics_path}")
    return cv


def _print_summary(cv: CVResult) -> None:
    print()
    print("=" * 78)
    print(f" STAGE 1  cross-validation over {len(cv.folds)} folds")
    print("=" * 78)
    print(f"{'held out':<40} {'val g/ng':>9} {'acc':>8} "
          f"{'good':>6} {'notgood':>8} {'ep':>5}")
    print("-" * 78)
    for f in cv.folds:
        bal = f"{f.n_val_good}/{f.n_val_not_good}"
        degenerate = "!" if min(f.n_val_good, f.n_val_not_good) == 0 else " "
        print(
            f"{f.val_file[:39]:<40} {bal:>8}{degenerate} "
            f"{f.accuracy * 100:7.2f}% {f.good_recall:6.2f} "
            f"{f.not_good_recall:8.2f} {f.best_epoch:5d}"
        )
    print("-" * 78)
    print(
        f"accuracy   mean {cv.mean_accuracy * 100:6.2f}%  "
        f"std {cv.std_accuracy * 100:5.2f}  "
        f"min {cv.min_accuracy * 100:.2f}  max {cv.max_accuracy * 100:.2f}"
    )
    print(
        f"good recall mean {cv.mean_good_recall:6.2f}  "
        f"std {cv.std_good_recall:5.2f}"
    )
    print(f"folds with good recall ~0: {cv.zero_good_recall_folds}/{len(cv.folds)}")
    if any(min(f.n_val_good, f.n_val_not_good) == 0 for f in cv.folds):
        print()
        print("(!) = validation set is SINGLE-CLASS, so early stopping there was")
        print("    blind to the other class. Use balanced folds (the default).")


def main(argv: Optional[List[str]] = None) -> int:
    repo_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..")
    )
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    p = argparse.ArgumentParser(description="Leave-one-file-out CV for stage 1.")
    p.add_argument("--data-root", default="data/raw")
    p.add_argument("--seed", type=int, default=42,
                   help="Seed for weight init and the per-fold test pick.")
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-3,
                   help="L2 penalty. The 2-fold experiment raised this to 1e-2 "
                        "to test whether the epoch-1 stall is overfitting.")
    p.add_argument("--folds-good-only", action="store_true",
                   help="Hold out one `good` file per fold (OLD behaviour: the "
                        "val set is then 100%% good and early stopping is blind "
                        "to not_good). Kept only for comparison.")
    p.add_argument("--balanced-folds", dest="balanced_folds",
                   action="store_true", default=True,
                   help="Hold out one file PER CLASS each fold (default).")
    p.add_argument("--no-balanced-folds", dest="balanced_folds",
                   action="store_false",
                   help="Legacy one-file folds, for A/B comparison.")
    p.add_argument("--mode-safe-folds", action="store_true",
                   help="Balanced folds that hold out only HIGH-cluster `good` "
                        "files, so all low-cluster files always stay in train.")
    p.add_argument("--rotate-test", action="store_true",
                   help="Rotate the per-fold test pick so each fold tests "
                        "DIFFERENT files. Without this, all folds share 2-3 "
                        "test files and independent folds are an illusion.")
    p.add_argument("--output", default="ml/artifacts/stage1_cv.pt")
    args = p.parse_args(argv)

    cv = run_cv(
        data_root=args.data_root,
        seed=args.seed,
        epochs=args.epochs,
        patience=args.patience,
        lr=args.lr,
        folds_good_only=args.folds_good_only,
        balanced_folds=args.balanced_folds,
        mode_safe_folds=args.mode_safe_folds,
        rotate_test=args.rotate_test,
        weight_decay=args.weight_decay,
        output_path=args.output,
    )
    _print_summary(cv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
