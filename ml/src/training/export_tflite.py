"""Export the trained 1D-CNN to TFLite (float32 + int8) for TFLite Micro.

Chain (identical to motor-health-edge-ai, adapted to this model's shape):

    .pt checkpoint
      -> torch.onnx.export   (opset 17)
      -> onnx2tf             (ONNX -> SavedModel + .tflite)
      -> TFLiteConverter     (int8, full integer, representative from TRAIN)
      -> .tflite files in cfg.output_dir/tflite/

Every stage is gated against the PyTorch reference, so a bad conversion fails
loudly here instead of silently on the microcontroller.

Usage (from the repo root, with the TF-enabled venv):
    python -m ml.src.training.export_tflite
    python -m ml.src.training.export_tflite --checkpoint ml/artifacts/air_quality_cnn.pt

If onnx2tf / tensorflow are not installed the script exits with an install hint
rather than a traceback -- torch has no TFLite exporter, so they are required
for this step only (training works without them).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass
class ExportResult:
    float_path: str
    int8_path: str
    float_kb: float
    int8_kb: float
    onnx_max_diff: float
    float_max_diff: float
    int8_max_diff: float
    int8_accuracy: float
    torch_accuracy: float
    n_test: int
    input_shape: List[int]
    input_scale: float
    input_zero_point: int
    output_scale: float
    output_zero_point: int


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _load_checkpoint(ckpt_path: str):
    """Load the .pt produced by cnn_train and rebuild the matching model."""
    from .model import build_model

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model(
        in_channels=ckpt["n_channels"],
        n_classes=len(ckpt["class_names"]),
        window_size=ckpt["window_size"],
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def _quantize(x_float: np.ndarray, scale: float, zero_point: int) -> np.ndarray:
    """float -> int8 with clamping (mirrors what the firmware must do)."""
    return np.clip(np.round(x_float / scale + zero_point), -128, 127).astype(np.int8)


def _dequantize(y_raw: np.ndarray, scale: float, zero_point: int) -> np.ndarray:
    """int8 -> float (turns int8 logits back into comparable numbers)."""
    return (y_raw.astype(np.float32) - zero_point) * scale


# ---------------------------------------------------------------------------
# main export routine
# ---------------------------------------------------------------------------
def export(
    checkpoint_path: str,
    output_dir: str,
    data_root: str | None = None,
    window_size: int | None = None,
    stride: int | None = None,
    test_size: float | None = None,
    split_mode: str | None = None,
    guard_rows: int | None = None,
    accuracy_floor: float = 0.70,
    skip_accuracy_gate: bool = False,
) -> ExportResult:
    # --- imports that need TF; give a clear message if absent -------------
    try:
        import tensorflow as tf
    except ImportError:
        raise SystemExit(
            "TensorFlow is required for TFLite export (torch has no TFLite "
            "exporter). Install it in the venv, e.g.:\n"
            "  pip install tensorflow onnx onnxruntime onnx2tf onnx_graphsurgeon"
        )
    try:
        import onnxruntime as ort
    except ImportError:
        raise SystemExit("onnxruntime is required for the ONNX gate: pip install onnxruntime")

    ckpt_path = Path(checkpoint_path).resolve()
    if not ckpt_path.exists():
        raise SystemExit(f"Checkpoint not found: {ckpt_path}")

    out_dir = Path(output_dir).resolve()
    tflite_dir = out_dir / "tflite"
    onnx_dir = out_dir / "onnx"
    saved_dir = tflite_dir / "saved_model"
    for d in (tflite_dir, onnx_dir):
        d.mkdir(parents=True, exist_ok=True)

    # ---------------- STEP 1: model + reference data ----------------------
    print("=" * 62)
    print(" STEP 1/8  Load checkpoint")
    print("=" * 62)
    model, ckpt = _load_checkpoint(str(ckpt_path))
    n_channels = int(ckpt["n_channels"])
    window = int(ckpt["window_size"])
    class_names = list(ckpt["class_names"])
    print(f"Channels: {n_channels}   Window: {window}   Classes: {class_names}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Normalised test/train windows, rebuilt with the SAME settings as the
    # training run, so the int8 accuracy below is honest and comparable.
    from ..config import PipelineConfig
    from .cnn_dataset import build_cnn_data

    cfg = PipelineConfig()
    if data_root:
        cfg.data_root = data_root
    cfg.window_size = window_size or window
    if stride is not None:
        cfg.window_stride = stride
    if test_size is not None:
        cfg.test_size = test_size
    if split_mode:
        cfg.split_mode = split_mode
    if guard_rows is not None:
        cfg.guard_rows = guard_rows
    cfg.resolve()

    try:
        data = build_cnn_data(cfg)
    except ValueError as exc:
        print(f"ERROR rebuilding the data split: {exc}")
        raise SystemExit(1)

    print(f"Split: {len(data.y_train)} train / {len(data.y_test)} test windows "
          f"({data.split_mode})")

    X_test = data.X_test.astype(np.float32)
    y_test = data.y_test.astype(np.int64)
    X_train = data.X_train.astype(np.float32)

    # ---------------- STEP 2: PyTorch reference --------------------------
    print()
    print("=" * 62)
    print(" STEP 2/8  PyTorch reference")
    print("=" * 62)
    with torch.no_grad():
        torch_logits = model(torch.from_numpy(X_test)).numpy()
    torch_acc = float((torch_logits.argmax(1) == y_test).mean())
    print(f"PyTorch test accuracy: {torch_acc:.4f}  ({len(data.y_test)} windows)")

    sample = X_test[:1]  # (1, C, W) PyTorch layout

    # ---------------- STEP 3: torch -> ONNX -------------------------------
    print()
    print("=" * 62)
    print(" STEP 3/8  torch -> ONNX (opset 17)")
    print("=" * 62)
    onnx_path = onnx_dir / "air_quality_cnn.onnx"
    torch.onnx.export(
        model,
        torch.from_numpy(sample),
        str(onnx_path),
        input_names=["input"],
        output_names=["output"],
        opset_version=17,          # needed for AvgPool1d -> AdaptiveAvgPool
        do_constant_folding=True,
        dynamic_axes=None,
        verbose=False,
        dynamo=False,
    )
    print(f"Wrote {onnx_path.name} ({onnx_path.stat().st_size / 1024:.1f} KB)")

    # ---------------- STEP 4: verify ONNX --------------------------------
    print()
    print("=" * 62)
    print(" STEP 4/8  Verify ONNX")
    print("=" * 62)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_logits = sess.run(None, {"input": sample})[0]
    onnx_diff = float(np.abs(onnx_logits - torch_logits[:1]).max())
    print(f"max |ONNX - PyTorch| = {onnx_diff:.3e}")
    if onnx_diff > 1e-4:
        raise SystemExit("ONNX diverged from PyTorch; refusing to continue.")
    print("ONNX matches PyTorch.")

    # ---------------- STEP 5: ONNX -> TF/TFLite --------------------------
    print()
    print("=" * 62)
    print(" STEP 5/8  ONNX -> TFLite (onnx2tf)")
    print("=" * 62)
    if saved_dir.exists():
        shutil.rmtree(saved_dir)

    # onnx2tf is a console script; use the one next to the running interpreter
    # so this works whether or not the venv is activated.
    onnx2tf_exe = Path(sys.executable).parent / "onnx2tf"
    if not Path(onnx2tf_exe).exists():
        raise SystemExit(f"onnx2tf not found next to interpreter ({onnx2tf_exe}). "
                         "pip install onnx2tf")
    cmd = [str(onnx2tf_exe), "-i", str(onnx_path), "-o", str(saved_dir),
           "-nuo", "-kat", "input", "--non_verbose"]
    print("Running onnx2tf ...")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout[-3000:])
        print(proc.stderr[-3000:])
        raise SystemExit("onnx2tf failed.")

    produced = sorted(saved_dir.glob("*.tflite"))
    print(f"onnx2tf produced: {[p.name for p in produced]}")
    if not produced:
        raise SystemExit("onnx2tf produced no .tflite files.")

    # onnx2tf emits both float16 and float32. Always take float32 explicitly:
    # picking [0] silently selects float16 and adds avoidable error before
    # quantization.
    f32 = [p for p in produced if "float32" in p.name]
    if not f32:
        raise SystemExit(f"No float32 .tflite among {[p.name for p in produced]}")
    float_path = tflite_dir / "air_quality_cnn_float32.tflite"
    shutil.copy(f32[0], float_path)
    print(f"Wrote {float_path.name} ({float_path.stat().st_size / 1024:.1f} KB)")

    # ---------------- STEP 6: verify float TFLite ------------------------
    print()
    print("=" * 62)
    print(" STEP 6/8  Verify float32 TFLite")
    print("=" * 62)
    interp = tf.lite.Interpreter(model_path=str(float_path))
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    tf_shape = tuple(int(v) for v in in_det["shape"])
    print(f"TFLite input shape {tf_shape}  dtype {in_det['dtype'].__name__}")

    # onnx2tf may keep (C, W) or convert to channels-last (W, C). Adapt once
    # and reuse the decision for quantization and accuracy.
    if tf_shape == (1, n_channels, window):
        to_tf = lambda a: a                                 # noqa: E731
        layout = "channels_first"
    elif tf_shape == (1, window, n_channels):
        to_tf = lambda a: np.transpose(a, (0, 2, 1))        # noqa: E731
        layout = "channels_last"
    else:
        raise SystemExit(f"Unexpected TFLite input shape {tf_shape}")
    print(f"Layout: {layout}")

    interp.set_tensor(in_det["index"], to_tf(sample).astype(np.float32))
    interp.invoke()
    float_logits = interp.get_tensor(out_det["index"])[0]
    float_diff = float(np.abs(float_logits - torch_logits[0]).max())
    print(f"max |TFLite-float - PyTorch| = {float_diff:.3e}")
    if float_diff > 1e-2:
        raise SystemExit("Float TFLite diverged from PyTorch.")
    print("Float TFLite matches PyTorch.")

    # ---------------- STEP 7: int8 quantization --------------------------
    print()
    print("=" * 62)
    print(" STEP 7/8  Full-integer int8 quantization")
    print("=" * 62)
    rep_data = to_tf(X_train)

    def rep_gen():
        for i in range(len(rep_data)):
            yield [rep_data[i:i + 1].astype(np.float32)]

    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_dir))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = rep_gen
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    # Pure int8 in/out: no float wrapper ops the MCU would have to emulate.
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    int8_bytes = converter.convert()

    int8_path = tflite_dir / "air_quality_cnn_int8.tflite"
    int8_path.write_bytes(int8_bytes)
    print(f"Wrote {int8_path.name} ({len(int8_bytes) / 1024:.1f} KB)")

    # ---------------- STEP 8: verify int8 + accuracy ---------------------
    print()
    print("=" * 62)
    print(" STEP 8/8  Verify int8 on the held-out test set")
    print("=" * 62)
    i8 = tf.lite.Interpreter(model_path=str(int8_path))
    i8.allocate_tensors()
    i8_in = i8.get_input_details()[0]
    i8_out = i8.get_output_details()[0]
    i_scale, i_zero = i8_in["quantization"]
    o_scale, o_zero = i8_out["quantization"]
    print(f"int8 input  {tuple(int(v) for v in i8_in['shape'])}  "
          f"scale={i_scale:.6f} zero={i_zero}")
    print(f"int8 output {tuple(int(v) for v in i8_out['shape'])}  "
          f"scale={o_scale:.6f} zero={o_zero}")

    X_test_tf = to_tf(X_test)
    int8_logits_one = None
    correct = 0
    for i in range(len(X_test_tf)):
        x = X_test_tf[i:i + 1]
        i8.set_tensor(i8_in["index"], _quantize(x, i_scale, i_zero))
        i8.invoke()
        raw = i8.get_tensor(i8_out["index"])[0]
        deq = _dequantize(raw, o_scale, o_zero)
        if i == 0:
            int8_logits_one = deq
        if int(deq.argmax()) == int(y_test[i]):
            correct += 1

    int8_acc = correct / max(len(X_test_tf), 1)
    int8_diff = float(np.abs(int8_logits_one - torch_logits[0]).max())
    print(f"max |int8 - PyTorch| on sample 0 = {int8_diff:.3e}")
    print(f"int8 test accuracy: {int8_acc:.4f}  ({correct}/{len(X_test_tf)})")
    print(f"PyTorch  accuracy : {torch_acc:.4f}")

    if not skip_accuracy_gate and int8_acc < accuracy_floor:
        raise SystemExit(
            f"int8 accuracy {int8_acc:.2%} fell below the {accuracy_floor:.0%} "
            "gate (or --skip-accuracy-gate to override)."
        )

    result = ExportResult(
        float_path=str(float_path),
        int8_path=str(int8_path),
        float_kb=round(float_path.stat().st_size / 1024, 1),
        int8_kb=round(len(int8_bytes) / 1024, 1),
        onnx_max_diff=onnx_diff,
        float_max_diff=float_diff,
        int8_max_diff=int8_diff,
        int8_accuracy=int8_acc,
        torch_accuracy=torch_acc,
        n_test=int(len(data.y_test)),
        input_shape=list(tf_shape),
        input_scale=float(i_scale),
        input_zero_point=int(i_zero),
        output_scale=float(o_scale),
        output_zero_point=int(o_zero),
    )

    # Persist the exact numbers the firmware needs (norm params + quant).
    sidecar = {
        "class_names": class_names,
        "feature_cols": ckpt["feature_cols"],
        "window_size": window,
        "n_channels": n_channels,
        "layout": layout,
        "mean": np.asarray(data.mean).tolist(),
        "std": np.asarray(data.std).tolist(),
        "input_shape": list(tf_shape),
        "input_scale": float(i_scale),
        "input_zero_point": int(i_zero),
        "output_scale": float(o_scale),
        "output_zero_point": int(o_zero),
        "metrics": result.__dict__,
    }
    (tflite_dir / "model_params.json").write_text(json.dumps(sidecar, indent=2))

    print()
    print("=" * 62)
    print(" EXPORT COMPLETE")
    print("=" * 62)
    print(f"float32 : {float_path} ({result.float_kb} KB)")
    print(f"int8    : {int8_path} ({result.int8_kb} KB)")
    print(f"params  : {tflite_dir / 'model_params.json'}")
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export the air-quality CNN to TFLite.")
    p.add_argument("--checkpoint", default=None,
                   help="Path to the .pt from cnn_train (default: <output-dir>/air_quality_cnn.pt)")
    p.add_argument("--output-dir", default=None, help="Artifacts dir")
    # Data flags must MATCH the training run, otherwise the int8 accuracy
    # check runs on a different split and stops being comparable.
    p.add_argument("--data-root", default=None)
    p.add_argument("--window-size", type=int, default=None)
    p.add_argument("--stride", type=int, default=None)
    p.add_argument("--test-size", type=float, default=None)
    p.add_argument("--split-by-file", action="store_true")
    p.add_argument("--guard-rows", type=int, default=None)
    p.add_argument("--accuracy-floor", type=float, default=0.70)
    p.add_argument("--skip-accuracy-gate", action="store_true")
    return p.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.output_dir).resolve() if args.output_dir else REPO_ROOT / "ml" / "artifacts"
    ckpt = Path(args.checkpoint).resolve() if args.checkpoint else out_dir / "air_quality_cnn.pt"

    export(
        checkpoint_path=str(ckpt),
        output_dir=str(out_dir),
        data_root=args.data_root,
        window_size=args.window_size,
        stride=args.stride,
        test_size=args.test_size,
        split_mode="file" if args.split_by_file else None,
        guard_rows=args.guard_rows,
        accuracy_floor=args.accuracy_floor,
        skip_accuracy_gate=args.skip_accuracy_gate,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
