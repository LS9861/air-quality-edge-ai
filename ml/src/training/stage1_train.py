"""Train stage 1 of the two-stage pipeline: a CNN for good vs not-good.

This is the *only* learned decision in the system. Stage 2 (moderate vs poor)
is a measured threshold on the raw `n03` channel - see `two_stage_data.py`.

Why a separate trainer
----------------------
The 3-class model collapsed on some seeds (`good` recall exactly 0.00 while
`moderate`/`poor` held ~1.00). That made the failure invisible in the headline
accuracy. Here the headline number *is* the hard boundary, so a seed sweep
directly measures "is good/not-good learnable at all?" with nothing else mixed
in.

Usage (from the repo root):
    python -m ml.src.training.stage1_train --data-root data/raw --split-by-file
    python -m ml.src.training.stage1_train --seed 0 --lr 3e-4 --patience 30

Writes into --output-dir:
    stage1_cnn.pt              best state_dict + normalisation metadata
    stage1_cnn_metrics.json    accuracy, recall, confusion, per-epoch history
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
from .cnn_dataset import CNNData, make_loaders
from .model import build_model
from .two_stage_data import build_two_stage_data


@dataclass
class Stage1Result:
    accuracy: float
    per_class_recall: Dict[str, float]
    confusion: List[List[int]]
    epoch_metrics: List[Dict[str, float]]
    best_epoch: int
    model_path: str
    n_parameters: int
    n_train: int
    n_test: int
    n_val: int
    class_names: List[str]
    window_size: int
    n_channels: int
    threshold: float
    seed: int
    train_files: List[str] = field(default_factory=list)
    val_files: List[str] = field(default_factory=list)
    test_files: List[str] = field(default_factory=list)


def _evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    preds, targets = [], []
    total = 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            total += criterion(logits, y).item() * x.size(0)
            preds.append(logits.argmax(dim=1).cpu().numpy())
            targets.append(y.cpu().numpy())
    return (
        np.concatenate(preds),
        np.concatenate(targets),
        total / max(len(loader.dataset), 1),
    )


def _confusion(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def train_stage1(
    data: CNNData,
    epochs: int = 120,
    batch_size: int = 32,
    lr: float = 3e-4,
    weight_decay: float = 1e-3,
    dropout: float = 0.3,
    patience: int = 30,
    seed: int = 42,
    output_path: str = "ml/artifacts/stage1_cnn.pt",
    good_weight: float = 1.0,
    device: str | None = None,
) -> Stage1Result:
    """Fit stage 1. `good_weight` optionally upweights the good class in the loss.

    Default 1.0 = plain CrossEntropy. If `good` recall sits at 0.00 across
    seeds, a weight > 1 is the cheap experiment - but note that 0.00 usually
    means the boundary was never found, not that it was found weakly, so do not
    expect a weight to rescue it. Measure, do not assume.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    train_loader, test_loader, val_loader = make_loaders(
        data, batch_size=batch_size, seed=seed
    )
    if val_loader is None:
        raise SystemExit(
            "stage 1 needs a validation split to early-stop on. "
            "Use --split-by-file without --two-way."
        )
    early = val_loader

    model = build_model(
        in_channels=data.n_channels,
        n_classes=data.n_classes,      # 2
        window_size=data.window_size,
        dropout=dropout,
    ).to(dev)
    n_params = model.n_parameters()

    # class order is ["not_good", "good"], so index 1 is "good"
    w = torch.tensor([1.0, float(good_weight)], dtype=torch.float32, device=dev)
    criterion = nn.CrossEntropyLoss(weight=w)
    optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_loss, best_state, best_epoch, no_improve = float("inf"), None, 0, 0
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

        _, _, val_loss = _evaluate(model, early, dev)
        history.append(
            {"epoch": epoch, "train_loss": train_loss, "val_loss": float(val_loss)}
        )

        marker = ""
        if val_loss < best_loss - 1e-4:
            best_loss = val_loss
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            best_epoch = epoch
            no_improve = 0
            marker = "  <- best"
        else:
            no_improve += 1

        if epoch % 10 == 0 or marker:
            print(f"Epoch {epoch:3d} | train={train_loss:.4f} | "
                  f"val={val_loss:.4f}{marker}")
        if no_improve >= patience:
            print(f"Early stopping at epoch {epoch} (best {best_epoch}).")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    preds, targets, _ = _evaluate(model, test_loader, dev)
    acc = float((preds == targets).mean()) if len(targets) else 0.0
    cm = _confusion(targets, preds, data.n_classes)
    recalls = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)
    per_class_recall = {
        name: float(recalls[i]) for i, name in enumerate(data.class_names)
    }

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
            "stage": 1,
            "train_files": data.train_files,
            "val_files": data.val_files,
            "test_files": data.test_files,
        },
        output_path,
    )

    result = Stage1Result(
        accuracy=acc,
        per_class_recall=per_class_recall,
        confusion=cm.tolist(),
        epoch_metrics=history,
        best_epoch=best_epoch,
        model_path=output_path,
        n_parameters=n_params,
        n_train=int(len(data.y_train)),
        n_test=int(len(data.y_test)),
        n_val=int(len(data.y_val)) if data.has_val else 0,
        class_names=data.class_names,
        window_size=data.window_size,
        n_channels=data.n_channels,
        threshold=0.0,
        seed=seed,
        train_files=data.train_files,
        val_files=data.val_files,
        test_files=data.test_files,
    )

    metrics_path = os.path.splitext(output_path)[0] + "_metrics.json"
    with open(metrics_path, "w") as fh:
        json.dump(asdict(result), fh, indent=2)
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train stage 1 (good vs not-good) of the two-stage pipeline."
    )
    p.add_argument("--data-root", default=None)
    p.add_argument("--output-dir", default="ml/artifacts")
    p.add_argument("--window-size", type=int, default=50)
    p.add_argument("--stride", type=int, default=50)
    p.add_argument("--test-size", type=float, default=None)
    p.add_argument("--val-size", type=float, default=None)
    p.add_argument("--split-by-file", action="store_true", default=True)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--good-weight", type=float, default=1.0,
                   help="Loss weight on the 'good' class (experimental).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--quiet", action="store_true",
                   help="Only print the final result (for seed sweeps).")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    repo_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..")
    )
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    args = parse_args(argv)
    cfg = PipelineConfig(
        data_root=args.data_root or "data/raw",
        output_dir=args.output_dir,
        window_size=args.window_size,
        window_stride=args.stride,
        split_mode="file",
        three_way=True,
    )
    if args.test_size is not None:
        cfg.test_size = args.test_size
    if args.val_size is not None:
        cfg.val_size = args.val_size
    cfg = cfg.resolve()

    ts = build_two_stage_data(cfg)
    if not args.quiet:
        print(ts.describe())
        print()

    out_path = os.path.join(cfg.output_dir, "stage1_cnn.pt")
    if not args.quiet:
        print("=" * 64)
        print(" TRAIN STAGE 1  (good vs not-good)")
        print("=" * 64)

    res = train_stage1(
        ts.stage1,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        seed=args.seed,
        dropout=args.dropout,
        weight_decay=args.weight_decay,
        good_weight=args.good_weight,
        output_path=out_path,
    )
    res.threshold = ts.threshold
    # re-save so the metrics carry the threshold the model was built against
    metrics_path = os.path.splitext(out_path)[0] + "_metrics.json"
    with open(metrics_path, "w") as fh:
        json.dump(asdict(res), fh, indent=2)

    print()
    print(f"stage1 accuracy : {res.accuracy:.4f}  ({res.n_test} test windows)")
    print("per-class recall: " + ", ".join(
        f"{k}={v:.2f}" for k, v in res.per_class_recall.items()
    ))
    print("confusion (rows=true, cols=pred) over "
          f"{res.class_names}:")
    for row in res.confusion:
        print("  ", row)
    print(f"params: {res.n_parameters:,}   best epoch: {res.best_epoch}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
