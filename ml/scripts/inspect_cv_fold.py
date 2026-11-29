"""Look inside the stage-1 CV folds: what does each 67% fold actually predict?

Why: leave-one-file-out CV gave 5/7 folds at 100% and 2/7 at 67.44%, with
`good` recall a flat 1.00 everywhere and `not_good` recall dropping to 0.51.
A not_good recall of ~0.51 with an 11:1 class imbalance is the signature of
"predict everything as the majority class", and `best_epoch=1` says the model
concluded this before learning anything. This script checks that directly
instead of inferring it from the accuracy.

Run:  PYTHONPATH=. python -m ml.scripts.inspect_cv_fold --val good_6
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from ml.src.config import PipelineConfig
from ml.src.dataset import load_all
from ml.src.preprocess import clean, select_feature_columns
from ml.src.training.cnn_dataset import make_loaders
from ml.src.training.model import build_model
from ml.src.training.stage1_cv import _build_split_data


def _eval(model, loader, dev):
    model.eval()
    preds, targets, probs = [], [], []
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(dev))
            p = torch.softmax(logits, dim=1)
            preds.append(p.argmax(1).cpu().numpy())
            probs.append(p.cpu().numpy())
            targets.append(y.numpy())
    return (
        np.concatenate(preds),
        np.concatenate(targets),
        np.concatenate(probs),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", default="good_6",
                    help="substring of the held-out good file")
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
    print(f"val file = {val_file}")
    print(f"train {len(data.y_train)}  test {len(data.y_test)}")

    tr, te, va = make_loaders(data, batch_size=32, seed=a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(
        in_channels=data.n_channels,
        n_classes=2,
        window_size=data.window_size,
        dropout=0.3,
    ).to(dev)

    # A fold whose best_epoch==1 is the one to look at. The checkpoint written
    # by stage1_cv is the best state, so load it rather than retraining.
    ckpt = f"ml/artifacts/stage1_cv_good_{_fold_index(val_file)}_wd3.pt"
    state = torch.load(ckpt, map_location=dev, weights_only=False)
    model.load_state_dict(state["state_dict"])
    print(f"loaded {ckpt}")

    for name, loader in (("train", tr), ("val", va), ("test", te)):
        p, t, pr = _eval(model, loader, dev)
        cm = np.zeros((2, 2), int)
        for tt, pp in zip(t, p):
            cm[tt, pp] += 1
        print(f"\n{name}: confusion (rows=true 0=not_good 1=good, cols=pred)")
        print(cm)
        frac = {
            nm: float((p == i).mean()) for i, nm in enumerate(["not_good", "good"])
        }
        print(f"  predicted fraction: {frac}")
        print(f"  mean p(good) = {pr[:, 1].mean():.4f}")
        print(f"  p(good) percentiles 5/50/95 = "
              f"{np.percentile(pr[:, 1], 5):.3f} / "
              f"{np.percentile(pr[:, 1], 50):.3f} / "
              f"{np.percentile(pr[:, 1], 95):.3f}")

    # Is `good` vs not-good separable at all in this split? Look at where
    # train & test p(good) sit: overlapping distributions = no decision
    # boundary has been found, which is different from "boundary misplaced".
    p_tr, t_tr, pr_tr = _eval(model, tr, dev)
    p_te, t_te, pr_te = _eval(model, te, dev)
    print("\nper-target mean p(good):")
    for split, t, pr in (("train", t_tr, pr_tr), ("test", t_te, pr_te)):
        for lbl in (0, 1):
            m = t == lbl
            if m.any():
                print(f"  {split:5s} true={'good' if lbl else 'not_good':8s} "
                      f"n={m.sum():4d}  mean p(good)={pr[m, 1].mean():.4f}")


def _fold_index(val_file: str) -> int:
    """Fold index assigned by stage1_cv (1-based, sorted good files)."""
    import glob
    import os

    from ml.src.dataset import load_all as _la

    combined, _ = _la("data/raw")
    files = sorted(
        str(f) for f in combined.loc[combined["label"] == "good", "__source__"].unique()
    )
    assert val_file in files, files
    return files.index(val_file) + 1


if __name__ == "__main__":
    main()
