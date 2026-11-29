"""Show the first val_loss minimum for each fold - i.e. what early stopping saw.

If best_epoch == 1, val_loss never improved after the first epoch, which means
the model stopped before learning anything. That is a different failure from
"the boundary is ambiguous" and needs a different fix.
"""
from __future__ import annotations

import json
from pathlib import Path

for f in sorted(Path("ml/artifacts").glob("stage1_cv_good_*_wd3_metrics.json")):
    d = json.loads(f.read_text())
    em = d["epoch_metrics"]
    losses = [e["val_loss"] for e in em]
    best_i = min(range(len(losses)), key=lambda i: losses[i])
    val = (d.get("val_files") or ["?"])[0][:24]
    print(f"{val:<26} best_ep={d['best_epoch']:>4} "
          f"argmin_ep={best_i+1:>4}  "
          f"val[{losses[0]:.3f} -> {losses[best_i]:.3f}]  "
          f"n_epochs_run={len(losses)}")

    # Does the model ever leave the "predict good" degenerate state?
    tr = d.get("per_class_recall", {})
    print(f"{'':<26}   recall not_good={tr.get('not_good', 0):.2f} "
          f"good={tr.get('good', 0):.2f}")
