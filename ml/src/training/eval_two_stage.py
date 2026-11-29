"""Full two-stage evaluation: stage-1 CNN + stage-2 threshold -> 3-class report.

Why this is the number the project should be judged on
------------------------------------------------------
Stage 2 (moderate vs poor) scores 100% on test with zero learning, so the
system's real accuracy is *determined* by stage 1. Reporting stage-1 accuracy
(e.g. 90.70% over 7 leave-one-file-out folds) and calling it "the air quality
classifier" hides that: a stage-1 miss on a `moderate` window still lands on
"moderate" via stage 2, and only a `good`-vs-`poor` mistake costs a class.

So this composes the two decisions exactly as the firmware does, over the same
windows, and prints the 3-class confusion. It also reports the partition
against the 79.23% 3-class baseline so the redesign can be accepted or dropped
on evidence.

Run:
    PYTHONPATH=. python -m ml.src.training.eval_two_stage
    PYTHONPATH=. python -m ml.src.training.eval_two_stage \
        --weights ml/artifacts/stage1_cv_good_6_wd3.pt
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from ..config import PipelineConfig
from .cnn_dataset import build_cnn_data
from .model import build_model
from .two_stage_data import TwoStageData, build_two_stage_data


@dataclass
class TwoStageReport:
    stage1_accuracy: float
    stage1_good_recall: float
    stage1_not_good_recall: float
    stage2_accuracy: float
    end_to_end_accuracy: float
    confusion: List[List[int]]
    class_names: List[str]
    threshold: float
    n_test: int
    test_files: List[str]
    per_class_recall: Dict[str, float]
    weights: str


def _load_model(weights: str, data, device: torch.device):
    model = build_model(
        in_channels=data.n_channels,
        n_classes=2,
        window_size=data.window_size,
        dropout=0.3,
    ).to(device)
    state = torch.load(weights, map_location=device, weights_only=False)
    sd = state["state_dict"] if "state_dict" in state else state
    model.load_state_dict(sd)
    model.eval()
    return model


def _p_good(model, X: np.ndarray, device: torch.device, bs: int = 64) -> np.ndarray:
    out = []
    with torch.no_grad():
        for s in range(0, len(X), bs):
            xb = torch.from_numpy(X[s:s + bs]).to(device)
            out.append(torch.softmax(model(xb), dim=1)[:, 1].cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def predict_labels(
    p_good: np.ndarray,
    thr: np.ndarray,
    threshold: float,
    good_idx: int,
    poor_idx: int,
    class_names: List[str],
) -> np.ndarray:
    """Apply the firmware decision: CNN answers good/not-good, then threshold.

    Written as a standalone function (not inlined) so the firmware port in
    aq_model.cpp can be read side by side with it.
    """
    mod_idx = next(i for i in range(len(class_names))
                   if i not in (good_idx, poor_idx))
    out = np.empty(len(p_good), dtype=np.int64)
    is_good = p_good >= 0.5
    out[is_good] = good_idx
    rest = ~is_good
    out[rest & (thr < threshold)] = mod_idx
    out[rest & (thr >= threshold)] = poor_idx
    return out


def evaluate(
    ts: TwoStageData,
    weights: str,
    split: str = "test",
    device: Optional[str] = None,
) -> TwoStageReport:
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    s1 = ts.stage1
    X = s1.X_test if split == "test" else s1.X_val
    y1 = s1.y_test if split == "test" else s1.y_val
    y3 = ts.y3_test if split == "test" else ts.y3_val
    thr = ts.thr_test if split == "test" else ts.thr_val
    if X is None or y3 is None or thr is None:
        raise SystemExit(f"no {split} split available")

    model = _load_model(weights, s1, dev)
    p_good = _p_good(model, X, dev)

    # --- stage 1 alone (binary) ---
    pred1 = (p_good >= 0.5).astype(np.int64)
    stage1_acc = float((pred1 == y1).mean())
    good_rec = float(pred1[y1 == 1].mean()) if (y1 == 1).any() else 0.0
    ngood_rec = float((pred1[y1 == 0] == 0).mean()) if (y1 == 0).any() else 0.0

    # --- stage 2 alone (threshold only, ignoring the CNN) ---
    mod_idx = next(i for i in range(len(ts.class_names))
                   if i not in (ts.good_class_index, ts.poor_class_index))
    notgood = y3 != ts.good_class_index
    s2_ok = np.zeros(len(y3), dtype=bool)
    m_mod = notgood & (y3 == mod_idx)
    m_poor = y3 == ts.poor_class_index
    s2_ok[m_mod] = thr[m_mod] < ts.threshold
    s2_ok[m_poor] = thr[m_poor] >= ts.threshold
    s2_acc = float(s2_ok[notgood].mean()) if notgood.any() else 0.0

    # --- composed 3-class ---
    pred3 = predict_labels(
        p_good, thr, ts.threshold,
        ts.good_class_index, ts.poor_class_index, ts.class_names,
    )
    cm = np.zeros((len(ts.class_names), len(ts.class_names)), dtype=int)
    for t, p in zip(y3, pred3):
        cm[int(t), int(p)] += 1
    recalls = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)

    files = s1.test_files if split == "test" else s1.val_files
    return TwoStageReport(
        stage1_accuracy=stage1_acc,
        stage1_good_recall=good_rec,
        stage1_not_good_recall=ngood_rec,
        stage2_accuracy=s2_acc,
        end_to_end_accuracy=float((pred3 == y3).mean()),
        confusion=cm.tolist(),
        class_names=list(ts.class_names),
        threshold=ts.threshold,
        n_test=int(len(y3)),
        test_files=list(files),
        per_class_recall={
            n: float(recalls[i]) for i, n in enumerate(ts.class_names)
        },
        weights=weights,
    )


def _print(rep: TwoStageReport, baseline: Optional[float] = None) -> None:
    print("=" * 64)
    print(" TWO-STAGE  end-to-end (stage 1 CNN + stage 2 threshold)")
    print("=" * 64)
    print(f"weights        : {rep.weights}")
    print(f"test windows   : {rep.n_test}")
    print(f"test files     : {rep.test_files}")
    print(f"poor cutoff    : {rep.threshold:.0f}")
    print()
    print(f"stage 1 (good vs not-good) binary acc : {rep.stage1_accuracy:.4f}"
          f"   good={rep.stage1_good_recall:.2f} "
          f"not_good={rep.stage1_not_good_recall:.2f}")
    print(f"stage 2 (moderate vs poor) threshold  : {rep.stage2_accuracy:.4f}")
    print(f"END-TO-END 3-class accuracy           : "
          f"{rep.end_to_end_accuracy:.4f}")
    if baseline is not None:
        d = (rep.end_to_end_accuracy - baseline) * 100
        print(f"3-class baseline (single CNN)         : {baseline * 100:.2f}%"
              f"   delta {d:+.2f} pts")
    print()
    print(f"confusion (rows=true, cols=pred) over {rep.class_names}:")
    for i, row in enumerate(rep.confusion):
        print(f"  {rep.class_names[i]:<10} {row}")
    print("per-class recall: " + ", ".join(
        f"{k}={v:.2f}" for k, v in rep.per_class_recall.items()
    ))


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Evaluate the composed two-stage classifier."
    )
    ap.add_argument("--weights", default=None,
                    help="stage-1 checkpoint. Default: best CV fold checkpoint.")
    ap.add_argument("--split", choices=["test", "val"], default="test")
    ap.add_argument("--baseline", type=float, default=0.7923,
                    help="3-class single-CNN accuracy to compare against.")
    ap.add_argument("--json-out", default="ml/artifacts/two_stage_eval.json")
    a = ap.parse_args(argv)

    cfg = PipelineConfig(
        data_root="data/raw",
        window_size=50,
        window_stride=50,
        split_mode="file",
        three_way=True,
    ).resolve()

    weights = a.weights
    if weights is None:
        # Prefer a fold checkpoint written by stage1_cv (stage1_cv_<cls>_<n>_wdN)
        cands = sorted(glob.glob("ml/artifacts/stage1_cv_*_wd*.pt"))
        if not cands:
            raise SystemExit(
                "no stage-1 checkpoint found; run ml.src.training.stage1_cv first "
                "or pass --weights"
            )
        weights = cands[0]

    ts = build_two_stage_data(cfg)
    rep = evaluate(ts, weights, split=a.split)
    _print(rep, baseline=a.baseline)

    os.makedirs(os.path.dirname(os.path.abspath(a.json_out)), exist_ok=True)
    with open(a.json_out, "w") as fh:
        json.dump(asdict(rep), fh, indent=2)
    print(f"\nwrote {a.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
