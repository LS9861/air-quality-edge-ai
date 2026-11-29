"""Run a SINGLE leave-one-file-out fold and print the diagnostics that matter.

Why this is not just stage1_cv with a filter: the finding to explain is
`best_epoch=1`, and that is only interpretable alongside train/val/test loss
*at that epoch*. If train is still high the net has not fitted; if train has
plunged while val sits flat, it has fitted noise. Those two failures need
opposite fixes, and the headline accuracy cannot tell them apart.

So this prints, per epoch (sampled) and for the best state:
    train_loss, val_loss, and the test loss - the test loss is reported only
    for diagnosis, never used for stopping.

Usage:
    PYTHONPATH=. python -m ml.scripts.cv_single_fold --val good_2 --weight-decay 1e-3
    PYTHONPATH=. python -m ml.scripts.cv_single_fold --val good_2 --weight-decay 1e-2
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch
import torch.nn as nn

from ml.src.config import PipelineConfig
from ml.src.dataset import load_all
from ml.src.preprocess import clean, select_feature_columns
from ml.src.training.cnn_dataset import make_loaders
from ml.src.training.model import build_model
from ml.src.training.stage1_cv import _build_split_data


def _losses(model, loader, dev, crit):
    model.eval()
    tot, n = 0.0, 0
    preds, targets = [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(dev), y.to(dev)
            logits = model(x)
            tot += crit(logits, y).item() * x.size(0)
            n += x.size(0)
            preds.append(logits.argmax(1).cpu().numpy())
            targets.append(y.cpu().numpy())
    p, t = np.concatenate(preds), np.concatenate(targets)
    return tot / max(n, 1), float((p == t).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", required=True, help="substring of a good file")
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="", help="suffix for the checkpoint name")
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

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr, te, va = make_loaders(data, batch_size=32, seed=a.seed)

    model = build_model(
        in_channels=data.n_channels,
        n_classes=2,
        window_size=data.window_size,
        dropout=0.3,
    ).to(dev)
    w = torch.tensor([1.0, 1.0], dtype=torch.float32, device=dev)
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(
        model.parameters(), lr=a.lr, weight_decay=a.weight_decay
    )

    print(f"FOLD val={val_file}  wd={a.weight_decay:g}  lr={a.lr:g}")
    print(f"{'ep':>4} {'train_loss':>11} {'val_loss':>9} {'test_loss':>10}"
          f" {'train_acc':>10} {'val_acc':>8} {'test_acc':>9}")

    best_loss, best_state, best_ep, bad = float("inf"), None, 0, 0
    for ep in range(1, a.epochs + 1):
        model.train()
        run = 0.0
        for x, y in tr:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            run += loss.item() * x.size(0)
        tr_loss = run / len(tr.dataset)

        va_loss, va_acc = _losses(model, va, dev, crit)
        te_loss, te_acc = _losses(model, te, dev, crit)

        improved = va_loss < best_loss - 1e-4
        if improved:
            best_loss = va_loss
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
            best_ep = ep
            bad = 0
        else:
            bad += 1

        if ep <= 12 or improved or ep % 10 == 0:
            print(f"{ep:>4} {tr_loss:>11.4f} {va_loss:>9.4f} {te_loss:>10.4f}"
                  f" {'':>10} {va_acc:>8.3f} {te_acc:>9.3f}"
                  + ("   <- best" if improved else ""))
        if bad >= a.patience:
            print(f"  early stop at ep {ep} (best {best_ep})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    print(f"  BEST epoch {best_ep}  (val loss {best_loss:.4f})")

    # Trade-off view: what would a confidence threshold do on this fold?
    # Stage 1 answers "is this good"; unsure windows fall through to stage 2,
    # which is a threshold on a channel the CNN never saw. If a dead model
    # parks its probability on one side with high confidence, no threshold
    # helps - this check says whether that is what happens.
    model.eval()
    print("\n  confidence histogram on TEST  (mean p(good) by true class)")
    with torch.no_grad():
        probs, ys = [], []
        for x, y in te:
            p = torch.softmax(model(x.to(dev)), dim=1).cpu().numpy()
            probs.append(p)
            ys.append(y.numpy())
    P, Y = np.concatenate(probs), np.concatenate(ys)
    for lbl, nm in ((0, "not_good"), (1, "good")):
        m = Y == lbl
        if m.any():
            v = P[m, 1]
            print(f"    {nm:9s} n={int(m.sum()):4d}  "
                  f"p05 {np.percentile(v, 5):.3f}  med {np.median(v):.3f}  "
                  f"p95 {np.percentile(v, 95):.3f}")
    margin = P[:, 1].max()
    if a.tag:
        path = f"ml/artifacts/stage1_cv_{a.val.rsplit('_', 1)[0]}_{a.tag}.pt"
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({"state_dict": model.state_dict(),
                    "val_file": val_file,
                    "weight_decay": a.weight_decay}, path)
        print(f"  saved {path}")


if __name__ == "__main__":
    main()
