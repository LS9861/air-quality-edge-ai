"""Which test windows does the worst rotated fold (fold 4) get wrong?

fold 4 scored 89.60%, not_good recall 0.86. Every error is a bad-air window
called GOOD. Identifying their raw n03 shows whether they sit in the known
ambiguous 450-700 band or somewhere unexpected.

Run: PYTHONPATH=. python ml/scripts/inspect_fold4_errors.py
"""
from __future__ import annotations

import numpy as np
import torch

from ml.src.config import PipelineConfig
from ml.src.dataset import load_all
from ml.src.preprocess import clean, select_feature_columns
from ml.src.training.model import build_model
from ml.src.training.stage1_cv import (
    _build_split_data, _files_by_class, _mode_safe_fold_files,
)


def main() -> int:
    cfg = PipelineConfig(data_root="data/raw", window_size=50, window_stride=50,
                         split_mode="file", three_way=True, random_state=42).resolve()
    combined, _ = load_all(cfg.data_root)
    combined = clean(combined, cfg)
    fcols = select_feature_columns(combined, cfg)
    folds = _mode_safe_fold_files(combined, _files_by_class(combined))

    # fold 4 is the last one; its rotation shift is len(folds)-1
    k = len(folds)
    d = _build_split_data(combined, fcols, cfg, folds[k - 1],
                          require_balanced_val=True,
                          test_shift=k - 1, rotate_test=True)

    ckpt = "ml/artifacts/stage1_cv_good_4+moderate_4+poor_4_wd3.pt"
    c = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = build_model(c["n_channels"], len(c["class_names"]), c["window_size"])
    model.load_state_dict(c["state_dict"])
    model.eval()

    with torch.no_grad():
        logits = model(torch.from_numpy(d.X_test).float())
        pred = logits.argmax(1).numpy()

    n03_col = fcols.index("n03")
    n03 = d.X_test[:, n03_col, :] * d.std[n03_col] + d.mean[n03_col]
    per_win = np.median(n03, axis=1)

    wrong = np.flatnonzero(pred != d.y_test)
    print(f"fold {k}: test={d.test_files}")
    print(f"errors {len(wrong)}/{len(pred)}")
    print()
    print(f"{'idx':>4} {'true':>9} {'pred':>9} {'n03 med':>9}")
    for i in wrong:
        true = "good" if d.y_test[i] == 1 else "not_good"
        pr = "good" if pred[i] == 1 else "not_good"
        print(f"{i:>4} {true:>9} {pr:>9} {per_win[i]:>9.0f}")

    if len(wrong):
        print()
        print(f"error window n03: min={per_win[wrong].min():.0f} "
              f"med={np.median(per_win[wrong]):.0f} "
              f"max={per_win[wrong].max():.0f}")
        print("(known ambiguous band is 450-700; the stage-2 cutoff is 4537)")
    print()
    print(f"correct not_good n03: med={np.median(per_win[d.y_test == 0]):.0f}")
    print(f"correct good     n03: med={np.median(per_win[d.y_test == 1]):.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
