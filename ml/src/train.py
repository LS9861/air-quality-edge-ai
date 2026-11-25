"""Train a classifier on windowed data and save model + metadata.

Model type is configurable (random_forest / logistic_regression / svm), so this
same code trains on any labelled dataset. Metadata (feature order, class names,
window params, scaler) is saved alongside the model for consistent inference.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .config import PipelineConfig


@dataclass
class TrainResult:
    model_path: str
    accuracy: float
    report: str
    confusion: np.ndarray
    class_names: List[str]
    feature_cols: List[str]
    n_samples: int
    n_features: int
    extra: Dict = field(default_factory=dict)
    # NEW: how the split was done + resulting sizes (windows and files).
    split_mode: str = "window"
    n_train: int = 0
    n_test: int = 0
    test_files: List[str] = field(default_factory=list)
    train_files: List[str] = field(default_factory=list)
    # Per-class recall on the test set, keyed by class name (0.0..1.0).
    per_class_recall: Dict[str, float] = field(default_factory=dict)
    # Test rows whose true class has no training examples at all.
    unseen_test_windows: int = 0


def build_model(cfg: PipelineConfig) -> Pipeline:
    """Construct the estimator (with StandardScaler) using per-type params."""
    mtype = cfg.model_type.lower()

    # Start from that model type's defaults, then apply any user overrides.
    params = dict(cfg.default_params.get(mtype, {}))
    params.update(cfg.model_params)

    if mtype == "random_forest":
        est = RandomForestClassifier(**params)
        # Scaler is harmless for RF; keep pipeline uniform across model types.
        return Pipeline([("scaler", StandardScaler()), ("clf", est)])
    if mtype == "logistic_regression":
        params.setdefault("max_iter", 2000)
        est = LogisticRegression(**params)
        return Pipeline([("scaler", StandardScaler()), ("clf", est)])
    if mtype == "svm":
        params.setdefault("probability", True)
        est = SVC(**params)
        return Pipeline([("scaler", StandardScaler()), ("clf", est)])

    raise ValueError(
        f"Unknown model_type '{cfg.model_type}'. "
        "Use: random_forest, logistic_regression, svm"
    )


def train(
    X: np.ndarray,
    y: np.ndarray,
    class_names: List[str],
    feature_cols: List[str],
    cfg: PipelineConfig,
    sources: Optional[np.ndarray] = None,
) -> TrainResult:
    """Train, evaluate, and persist the model + metadata.

    Split behaviour is driven by `cfg.split_mode`:
      * "file"   -> whole recordings are held out (needs `sources`); honest.
      * "window" -> legacy random split over windows (may leak; sanity only).
    """
    if cfg.split_mode == "file":
        if sources is None:
            raise ValueError("split_mode='file' requires per-window sources.")
        from .split import split_by_file

        train_idx, test_idx, file_info = split_by_file(
            y, sources, cfg.test_size, cfg.random_state
        )
        train_files = sorted(file_info["train"])
        test_files = sorted(file_info["test"])
    elif cfg.split_mode == "window":
        from .split import split_random

        train_idx, test_idx = split_random(y, cfg.test_size, cfg.random_state)
        if sources is None:
            train_files, test_files = [], []
        else:
            train_files = sorted(set(sources[train_idx].tolist()))
            test_files = sorted(set(sources[test_idx].tolist()))
    else:
        raise ValueError(f"Unknown split_mode '{cfg.split_mode}'. Use: file, window")

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    # Test windows whose class never appears in train (possible with a file
    # split if every file of a class was held out).
    train_counts = np.bincount(y_train, minlength=len(class_names))
    unseen = int((train_counts[y_test] == 0).sum())

    model = build_model(cfg)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    report = classification_report(
        y_test, y_pred, target_names=class_names, zero_division=0
    )
    conf = confusion_matrix(y_test, y_pred, labels=list(range(len(class_names))))

    # Per-class recall = diagonal / row sum (0.0 where a class is absent in test).
    row_sums = conf.sum(axis=1)
    recalls = np.diag(conf) / np.maximum(row_sums, 1)
    per_class_recall = {
        name: float(recalls[i]) for i, name in enumerate(class_names)
    }

    os.makedirs(cfg.output_dir, exist_ok=True)
    model_path = os.path.join(cfg.output_dir, f"{cfg.model_name}.joblib")

    payload = {
        "model": model,
        "class_names": class_names,
        "feature_cols": feature_cols,
        "window_size": cfg.window_size,
        "window_stride": cfg.window_stride,
        "model_type": cfg.model_type,
        "split_mode": cfg.split_mode,
    }
    joblib.dump(payload, model_path)

    return TrainResult(
        model_path=model_path,
        accuracy=acc,
        report=report,
        confusion=conf,
        class_names=class_names,
        feature_cols=feature_cols,
        n_samples=int(X.shape[0]),
        n_features=int(X.shape[1]),
        split_mode=cfg.split_mode,
        n_train=int(len(train_idx)),
        n_test=int(len(test_idx)),
        test_files=test_files,
        train_files=train_files,
        per_class_recall=per_class_recall,
        unseen_test_windows=unseen,
    )
