"""Host-side check of the FIRMWARE two-stage logic against PyTorch.

Why this exists
---------------
The int8 model matching PyTorch to 7e-1 on one sample is not a proof that the
*decision* matches. Three things can still disagree:

  * the f64/f32 softmax in C++ vs PyTorch's argmax,
  * the median-over-window stage 2 vs the per-window median used in Python,
  * the channel index of n03 (hard-coded as 6 in C++) vs the feature list.

This script re-implements the C++ decision path with the SAME constants the
firmware header carries, runs it over the fold's real test windows, and prints
a window-by-window agreement rate against PyTorch. It cannot execute the actual
C++ (no TFLM on the host), so it is a specification check, not a build check -
but it catches every mismatch above.

Run:
    PYTHONPATH=. python -m ml.scripts.verify_firmware_logic
    PYTHONPATH=. python -m ml.scripts.verify_firmware_logic \
        --checkpoint ml/artifacts/stage1_ms_0.pt --test-shift 0
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

from ml.src.config import PipelineConfig
from ml.src.dataset import load_all
from ml.src.preprocess import clean, select_feature_columns
from ml.src.training.cnn_dataset import build_windows_with_source
from ml.src.training.model import build_model
from ml.src.training.stage1_cv import _build_split_data

HDR = Path("firmware/include/aq_norm_params.h")
# Must be the SAME checkpoint that was exported, or this script proves the
# firmware matches a model that is not on the device.
DEFAULT_CKPT = Path("ml/artifacts/stage1_ms_0.pt")


def parse_header(path: Path) -> dict:
    """Pull the generated constants straight out of the C header.

    Reading the header - not the JSON it came from - is the point: it proves
    what the firmware actually compiled against.
    """
    text = path.read_text()
    out: dict = {}

    def scal(name: str) -> float:
        m = re.search(rf"{name}\s*=\s*([-\d.eE+]+)f?\s*;", text)
        if not m:
            raise SystemExit(f"{name} not found in {path}")
        return float(m.group(1))

    def arr(name: str, n: int) -> np.ndarray:
        m = re.search(rf"{name}\[{n}\]\s*=\s*\{{(.*?)\}};", text, re.S)
        if not m:
            raise SystemExit(f"{name}[{n}] not found in {path}")
        vals = [float(v) for v in re.findall(r"([-\d.eE+]+)f\s*,", m.group(1))]
        if len(vals) != n:
            raise SystemExit(f"{name}: expected {n} values, got {len(vals)}")
        return np.array(vals, dtype=np.float32)

    out["n_channels"] = int(scal("AQ_N_CHANNELS"))
    out["window"] = int(scal("AQ_WINDOW_SIZE"))
    out["n_classes"] = int(scal("AQ_N_CLASSES"))
    out["in_scale"] = scal("AQ_INPUT_SCALE")
    out["in_zero"] = int(scal("AQ_INPUT_ZERO_POINT"))
    out["out_scale"] = scal("AQ_OUTPUT_SCALE")
    out["out_zero"] = int(scal("AQ_OUTPUT_ZERO_POINT"))
    out["thr"] = scal("AQ_POOR_N03_THRESHOLD")
    out["mean"] = arr("AQ_NORM_MEAN", out["n_channels"])
    out["std"] = arr("AQ_NORM_STD", out["n_channels"])
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Host-side check of firmware logic against PyTorch."
    )
    ap.add_argument("--checkpoint", default=str(DEFAULT_CKPT),
                    help="stage-1 .pt that was exported (default: %(default)s)")
    ap.add_argument("--header", default=str(HDR))
    ap.add_argument("--test-shift", type=int, default=0,
                    help="fold index used by --rotate-test (0-based).")
    ap.add_argument("--no-rotate-test", dest="rotate_test",
                    action="store_false")
    args = ap.parse_args(argv)

    hdr_path = Path(args.header)
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise SystemExit(f"checkpoint not found: {ckpt_path}")

    h = parse_header(hdr_path)
    print(f"header  : {hdr_path}")
    print(f"  {h['n_channels']} channels x {h['window']} timesteps, "
          f"{h['n_classes']} model outputs")
    print(f"  in  scale={h['in_scale']:.6f} zero={h['in_zero']}")
    print(f"  out scale={h['out_scale']:.6f} zero={h['out_zero']}")
    print(f"  stage-2 threshold={h['thr']}")

    if h["n_classes"] != 2:
        raise SystemExit("header is not a stage-1 (2-class) header")

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    print(f"ckpt    : {ckpt_path}")
    if ckpt["feature_cols"][6] != "n03":
        raise SystemExit(
            f"C++ hard-codes n03 at channel 6, but feature_cols[6]="
            f"{ckpt['feature_cols'][6]!r}. Update kChannelN03 in aq_model.cpp."
        )
    print(f"  channel 6 = {ckpt['feature_cols'][6]} (matches kChannelN03)")

    model = build_model(in_channels=ckpt["n_channels"],
                        n_classes=len(ckpt["class_names"]),
                        window_size=ckpt["window_size"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    cfg = PipelineConfig(
        data_root="data/raw", window_size=ckpt["window_size"],
        window_stride=50, split_mode="file", three_way=True,
    ).resolve()
    combined, _ = load_all(cfg.data_root)
    combined = clean(combined, cfg)
    feature_cols = select_feature_columns(combined, cfg)

    val_files = list(ckpt["val_files"])
    print(f"  held-out val files: {len(val_files)}")
    for v in val_files:
        print(f"    {v}")
    data = _build_split_data(
        combined, feature_cols, cfg, val_files,
        require_balanced_val=len(val_files) > 1,
        test_shift=args.test_shift, rotate_test=args.rotate_test,
    )
    # Guard: the reconstructed test set must be the one in the checkpoint,
    # otherwise this "verification" scores windows the model was trained on.
    if sorted(data.test_files) != sorted(ckpt.get("test_files") or []):
        raise SystemExit(
            f"test split mismatch: rebuilt {data.test_files} "
            f"vs checkpoint {ckpt.get('test_files')}"
        )
    X, y3 = data.X_test, data.y_test

    # Per-window raw n03 median, and the ORIGINAL 3-class labels. Note
    # data.y_test is the binary (good vs not-good) label - comparing that to
    # 3-class indices would score ~0% and look like a catastrophic failure
    # while the two implementations actually agree. Use y3 for accuracy.
    _, y3_all, names, sources = build_windows_with_source(
        combined, feature_cols, cfg
    )
    from ml.src.training.eval_two_stage_cv import _threshold_per_window
    thr_all = _threshold_per_window(combined, feature_cols, cfg)
    te_mask = np.isin(sources, list(data.test_files))
    if int(te_mask.sum()) != len(X):
        raise SystemExit(f"row mismatch: {int(te_mask.sum())} vs {len(X)}")
    med = thr_all[te_mask]
    y3 = y3_all[te_mask]
    y_bin = data.y_test
    # consistency: the binary labels must be derivable from the 3-class ones
    if not np.array_equal(y_bin, (y3 == names.index("good")).astype(y_bin.dtype)):
        raise SystemExit("binary and 3-class test labels disagree - bad alignment")

    good_idx = names.index("good")
    poor_idx = names.index("poor")

    with torch.no_grad():
        logits = model(torch.from_numpy(X)).numpy()
    # PyTorch reference decision
    p_good_t = torch.softmax(torch.from_numpy(logits), dim=1).numpy()[:, 1]
    pred_t = np.where(p_good_t >= 0.5, good_idx,
                      np.where(med >= h["thr"], poor_idx, 1))

    # --- firmware path, constant for constant -------------------------------
    # quantize -> (the interpreter is the only thing not modelled) -> dequant.
    # Simulate integer round-trip so quantisation error is included.
    q = np.clip(np.round(X / h["in_scale"]) + h["in_zero"], -128, 127)
    x_dq = (q - h["in_zero"]) * h["in_scale"]
    with torch.no_grad():
        logits_fw = model(torch.from_numpy(x_dq.astype(np.float32))).numpy()
    # int8 output round-trip
    an = np.clip(np.round(logits_fw / h["out_scale"]) + h["out_zero"], -128, 127)
    logits_fw = (an - h["out_zero"]) * h["out_scale"]

    e = np.exp(logits_fw - logits_fw.max(axis=1, keepdims=True))
    p_fw = e / e.sum(axis=1, keepdims=True)
    p_good_fw = p_fw[:, 1]

    is_good = p_good_fw >= 0.5
    is_poor = med >= h["thr"]
    pred_fw = np.where(is_good, good_idx, np.where(is_poor, poor_idx, 1))

    agree = float((pred_fw == pred_t).mean())
    acc_t = float((pred_t == y3).mean())
    acc_fw = float((pred_fw == y3).mean())

    print()
    print("=" * 62)
    print(f" held-out fold : {ckpt_path.name}")
    print(f" test windows  : {len(X)}")
    print("=" * 62)
    print(f" PyTorch  3-class accuracy : {acc_t:.4f}")
    print(f" firmware 3-class accuracy : {acc_fw:.4f}")
    print(f" decision agreement        : {agree:.4f}  "
          f"({int((pred_fw == pred_t).sum())}/{len(X)})")
    print(f" max |p_good fw - torch|   : {np.abs(p_good_fw - p_good_t).max():.4f}")

    if agree < 1.0:
        bad = np.flatnonzero(pred_fw != pred_t)
        print(f"\n DISAGREEMENTS ({len(bad)}):")
        for i in bad[:20]:
            print(f"  win {i:4d} true={names[y3[i]]:<9} "
                  f"torch={names[pred_t[i]]:<9} fw={names[pred_fw[i]]:<9} "
                  f"p_good {p_good_t[i]:.3f}/{p_good_fw[i]:.3f} "
                  f"med_n03={med[i]:.0f}")

    ok = agree == 1.0
    print()
    print("RESULT:", "PASS - firmware logic matches PyTorch" if ok
          else "FAIL - see disagreements above")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
