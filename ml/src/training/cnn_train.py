"""Train the air-quality 1D-CNN (PyTorch) with honest, file-level evaluation.

Mirrors motor-health-edge-ai/src/training/train.py: Adam + CrossEntropy,
early stopping on held-out loss, best-state checkpoint, confusion matrix and a
metrics JSON. Differences: class names/labels are discovered (not hardcoded),
and evaluation reports per-class recall so an unseen class is obvious.

Usage (from the repo root):
    python -m ml.src.training.cnn_train --data-root data/raw --split-by-file
    python -m ml.src.training.cnn_train --data-root data/dummy --epochs 20

Writes into cfg.output_dir (default ml/artifacts/):
    air_quality_cnn.pt        best state_dict + metadata
    air_quality_cnn_metrics.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass, field
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader

from ..config import PipelineConfig
from .cnn_dataset import CNNData, build_cnn_data, describe, make_loaders
from .model import build_model


@dataclass
class CNNResult:
    accuracy: float
    per_class_recall: Dict[str, float]
    confusion: List[List[int]]
    epoch_metrics: List[Dict[str, float]]
    best_epoch: int
    model_path: str
    n_parameters: int
    n_train: int
    n_test: int
    class_names: List[str]
    window_size: int
    n_channels: int
    split_mode: str
    train_files: List[str] = field(default_factory=list)
    val_files: List[str] = field(default_factory=list)
    test_files: List[str] = field(default_factory=list)
    unseen_test_windows: int = 0
    n_val: int = 0


def _evaluate(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (predictions, targets, mean loss) over a loader."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    preds, targets = [], []
    total_loss = 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            total_loss += criterion(logits, y).item() * x.size(0)
            preds.append(logits.argmax(dim=1).cpu().numpy())
            targets.append(y.cpu().numpy())
    return (
        np.concatenate(preds),
        np.concatenate(targets),
        total_loss / max(len(loader.dataset), 1),
    )


def _confusion(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """Confusion matrix without sklearn, to keep the CNN path dependency-light."""
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def train_cnn(
    data: CNNData,
    epochs: int = 80,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    dropout: float = 0.3,
    patience: int = 15,
    seed: int = 42,
    output_path: str = "ml/artifacts/air_quality_cnn.pt",
    device: str | None = None,
) -> CNNResult:
    """Fit the CNN, early-stop on test loss, save the best state_dict."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    train_loader, test_loader, val_loader = make_loaders(
        data, batch_size=batch_size, seed=seed
    )
    # Early stopping watches VAL when it exists. Falling back to TEST would
    # choose the epoch using the data we then report as accuracy, so we only
    # do that for the legacy two-way split (and say so).
    early_stop_loader = val_loader if val_loader is not None else test_loader
    if val_loader is None:
        print("[note] no validation files in this split; early stopping falls "
              "back to TEST - reported accuracy will be optimistic.")

    model = build_model(
        in_channels=data.n_channels,
        n_classes=data.n_classes,
        window_size=data.window_size,
        dropout=dropout,
    ).to(dev)
    n_params = model.n_parameters()

    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    no_improve = 0
    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for x, y in train_loader:
            x, y = x.to(dev), y.to(dev)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running += loss.item() * x.size(0)
        train_loss = running / max(len(train_loader.dataset), 1)

        _, _, val_loss = _evaluate(model, early_stop_loader, dev)
        history.append(
            {"epoch": epoch, "train_loss": train_loss, "val_loss": float(val_loss)}
        )

        marker = ""
        if val_loss < best_loss - 1e-4:
            best_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            no_improve = 0
            marker = "  <- best"
        else:
            no_improve += 1

        if epoch % 5 == 0 or marker:
            print(f"Epoch {epoch:3d} | train={train_loss:.4f} | val={val_loss:.4f}{marker}")

        if no_improve >= patience:
            print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}).")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    # ---- final honest evaluation on the held-out windows ----
    preds, targets, _ = _evaluate(model, test_loader, dev)
    acc = float((preds == targets).mean()) if len(targets) else 0.0
    cm = _confusion(targets, preds, data.n_classes)

    row_sums = cm.sum(axis=1)
    recalls = np.diag(cm) / np.maximum(row_sums, 1)
    per_class_recall = {
        name: float(recalls[i]) for i, name in enumerate(data.class_names)
    }

    # ---- persist checkpoint + metadata (firmware/export needs all of it) ----
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "class_names": data.class_names,
            "feature_cols": data.feature_cols,
            "window_size": data.window_size,
            "n_channels": data.n_channels,
            "mean": data.mean,
            "std": data.std,
            "split_mode": data.split_mode,
            "train_files": data.train_files,
            "val_files": data.val_files,
            "test_files": data.test_files,
        },
        output_path,
    )

    result = CNNResult(
        accuracy=acc,
        per_class_recall=per_class_recall,
        confusion=cm.tolist(),
        epoch_metrics=history,
        best_epoch=best_epoch,
        model_path=output_path,
        n_parameters=n_params,
        n_train=int(len(data.y_train)),
        n_test=int(len(data.y_test)),
        class_names=data.class_names,
        window_size=data.window_size,
        n_channels=data.n_channels,
        split_mode=data.split_mode,
        train_files=data.train_files,
        val_files=data.val_files,
        test_files=data.test_files,
        unseen_test_windows=data.unseen_test_windows,
        n_val=int(len(data.y_val)) if data.has_val else 0,
    )

    metrics_path = os.path.splitext(output_path)[0] + "_metrics.json"
    with open(metrics_path, "w") as fh:
        json.dump(asdict(result), fh, indent=2)
    return result


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the air-quality 1D-CNN.")
    p.add_argument("--data-root", default=None, help="Folder: <root>/<label>/*.csv")
    p.add_argument("--output-dir", default=None, help="Where to write artifacts")
    p.add_argument("--window-size", type=int, default=None, help="Timesteps per window")
    p.add_argument("--stride", type=int, default=None, help="Window step")
    p.add_argument("--test-size", type=float, default=None, help="Fraction held out")
    p.add_argument("--split-by-file", action="store_true",
                   help="Honest evaluation: hold out WHOLE recordings (needs >=2/class)")
    p.add_argument("--guard-rows", type=int, default=None,
                   help="Rows trimmed from each recording edge (file split only)")
    p.add_argument("--val-size", type=float, default=None,
                   help="Fraction of files per class reserved for validation")
    p.add_argument("--two-way", action="store_true",
                   help="Use train/test only. Early stopping then peeks at the "
                        "test set, so the accuracy is optimistic. Default is "
                        "the honest three-way train/val/test split.")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--seed", type=int, default=42,
                   help="Random seed. Runs vary a lot on small data, so a "
                        "good result should be reproduced with --seed.")
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    return p.parse_args(argv)


def _apply_args(cfg: PipelineConfig, args: argparse.Namespace) -> PipelineConfig:
    if args.data_root:
        cfg.data_root = args.data_root
    if args.output_dir:
        cfg.output_dir = args.output_dir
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
    if args.val_size is not None:
        cfg.val_size = args.val_size
    if args.two_way:
        cfg.three_way = False
    return cfg.resolve()


def main(argv: list[str] | None = None) -> int:
    # Allow `python -m ml.src.training.cnn_train` from the repo root.
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    args = parse_args(argv)
    cfg = _apply_args(PipelineConfig(), args)

    print("=" * 60)
    print(" BUILD CNN DATA")
    print("=" * 60)
    try:
        data = build_cnn_data(cfg)
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 1
    print(describe(data))
    if cfg.split_mode == "window":
        print("WARNING: window-level split leaks between adjacent windows;")
        print("         accuracy here is a mechanics check, not a result.")
    print()

    print("=" * 60)
    print(" TRAIN CNN")
    print("=" * 60)
    out_path = os.path.join(cfg.output_dir, "air_quality_cnn.pt")
    result = train_cnn(
        data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        seed=args.seed,
        dropout=args.dropout if args.dropout is not None else 0.3,
        weight_decay=args.weight_decay if args.weight_decay is not None else 1e-3,
        output_path=out_path,
    )
    print(f"Device-independent params: {result.n_parameters:,}")
    print(f"Checkpoint: {result.model_path}")
    print()
    print("=" * 60)
    print(" EVALUATION")
    print("=" * 60)
    print(f"Accuracy: {result.accuracy:.4f}  ({result.n_test} held-out windows)")
    print("Per-class recall: " + ", ".join(
        f"{k}={v:.2f}" for k, v in result.per_class_recall.items()
    ))
    print(f"Confusion matrix (rows=true, cols=pred) over {result.class_names}:")
    for row in result.confusion:
        print("  ", row)
    if result.unseen_test_windows:
        print(f"WARNING: {result.unseen_test_windows} test windows belong to a class "
              "with no training examples.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
