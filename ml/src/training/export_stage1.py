"""Export the stage-1 binary CNN (good vs not-good) to int8 TFLite.

Difference from `export_tflite.py`
---------------------------------
Same ONNX -> TFLite -> int8 chain, but two things change:

1. **2-class output**, not 3. The checkpoint records `class_names`
   == ["not_good", "good"], and the header/quantisation must follow.
2. **The split must be the fold the checkpoint was trained on**, not the
   default split. `export_tflite` calls `build_cnn_data(cfg)`, which for
   stage 1 would rebuild the *3-class* dataset and measure the int8 gate on
   entirely different windows. This module instead takes the checkpoint's own
   `val_files` list, re-derives that exact leave-one-file-out split, and
   evaluates the int8 model on that fold's test files.

That second point is the whole reason this is a separate module. A green
"int8 accuracy" line computed on the wrong split is worse than no line at all.

Run:
    PYTHONPATH=. python -m ml.src.training.export_stage1
    PYTHONPATH=. python -m ml.src.training.export_stage1 \
        --checkpoint ml/artifacts/stage1_ms_0.pt --test-shift 0
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch


@dataclass
class Stage1ExportResult:
    checkpoint: str
    float_path: str
    int8_path: str
    float_kb: float
    int8_kb: float
    n_parameters: int
    onnx_max_diff: float
    float_max_diff: float
    int8_max_diff: float
    torch_accuracy: float
    int8_accuracy: float
    n_test: int
    val_files: List[str]
    test_files: List[str]
    input_shape: List[int]
    input_scale: float
    input_zero_point: int
    output_scale: float
    output_zero_point: int


def _quantize(x: np.ndarray, scale: float, zp: int) -> np.ndarray:
    return np.clip(np.round(x / scale + zp), -128, 127).astype(np.int8)


def _dequantize(y: np.ndarray, scale: float, zp: int) -> np.ndarray:
    return (y.astype(np.float32) - zp) * scale


def export(
    checkpoint_path: str,
    output_dir: str = "ml/artifacts",
    data_root: str = "data/raw",
    accuracy_floor: float = 0.60,
    skip_accuracy_gate: bool = False,
    test_shift: int = 0,
    rotate_test: bool = True,
) -> Stage1ExportResult:
    try:
        import tensorflow as tf
    except ImportError:
        raise SystemExit(
            "TensorFlow is required for TFLite export. Install it in the venv:\n"
            "  pip install tensorflow onnx onnxruntime onnx2tf onnx_graphsurgeon"
        )
    try:
        import onnxruntime as ort
    except ImportError:
        raise SystemExit("onnxruntime is required: pip install onnxruntime")

    from ..config import PipelineConfig
    from ..dataset import load_all
    from ..preprocess import clean, select_feature_columns
    from .model import build_model
    from .stage1_cv import _build_split_data

    ckpt_path = Path(checkpoint_path).resolve()
    if not ckpt_path.exists():
        raise SystemExit(f"Checkpoint not found: {ckpt_path}")

    out_dir = Path(output_dir).resolve()
    tflite_dir = out_dir / "tflite"
    onnx_dir = out_dir / "onnx"
    saved_dir = tflite_dir / "saved_model_stage1"
    for d in (tflite_dir, onnx_dir):
        d.mkdir(parents=True, exist_ok=True)

    # ---------------- STEP 1: checkpoint + its exact split ----------------
    print("=" * 62)
    print(" STEP 1/8  Load stage-1 checkpoint and re-derive its split")
    print("=" * 62)
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if ckpt.get("stage") != 1:
        raise SystemExit(
            f"{ckpt_path.name} is not a stage-1 checkpoint "
            f"(stage={ckpt.get('stage')}). Use export_tflite.py for the "
            "3-class model."
        )
    class_names = list(ckpt["class_names"])
    n_channels = int(ckpt["n_channels"])
    window = int(ckpt["window_size"])
    feature_cols = list(ckpt["feature_cols"])
    mean = np.asarray(ckpt["mean"], dtype=np.float32)
    std = np.asarray(ckpt["std"], dtype=np.float32)
    val_files = list(ckpt.get("val_files") or [])
    if not val_files:
        raise SystemExit(
            "checkpoint has no val_files; cannot re-derive its fold. "
            "Retrain with stage1_train (it records the split)."
        )
    # Mode-safe / balanced folds hold out one file *per class*, so val_files is
    # a list of three, not one. The old code took val_files[0] and rebuilt only
    # the `good` skeleton of the fold, which then tripped the test-set guard
    # below for a reason that looked unrelated to the real cause.
    val_file = val_files[0] if len(val_files) == 1 else val_files
    print(f"Checkpoint        : {ckpt_path.name}")
    print(f"Classes           : {class_names} (positive index = good)")
    print(f"Geometry          : {n_channels} channels x {window} timesteps")
    print(f"Held-out val files: {len(val_files)}")
    for _v in val_files:
        print(f"                    {_v}")

    model = build_model(
        in_channels=n_channels, n_classes=len(class_names),
        window_size=window, dropout=0.3,
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters        : {n_params:,}")

    cfg = PipelineConfig(
        data_root=data_root, window_size=window, window_stride=50,
        split_mode="file", three_way=True,
    ).resolve()

    combined, _ = load_all(cfg.data_root)
    combined = clean(combined, cfg)
    feature_cols_now = select_feature_columns(combined, cfg)
    if feature_cols_now != feature_cols:
        raise SystemExit(
            "feature column list changed since training:\n"
            f"  checkpoint: {feature_cols}\n  now       : {feature_cols_now}"
        )

    # `require_balanced_val` and `rotate_test` MUST match how the fold was
    # trained, otherwise the pool from which the test files are drawn changes
    # and the rebuilt test set silently differs from the checkpoint's record.
    # Defaults are chosen to reproduce stage1_cv's --mode-safe-folds
    # --rotate-test run, which is what produced today's checkpoints.
    data = _build_split_data(
        combined, feature_cols, cfg, val_file,
        require_balanced_val=len(val_files) > 1,
        test_shift=test_shift, rotate_test=rotate_test,
    )
    # Guard: the rebuilt split must match the checkpoint's record, otherwise
    # the int8 gate below scores a different dataset than the one trained on.
    if sorted(data.val_files) != sorted(val_files):
        raise SystemExit(
            f"split mismatch: rebuilt val {data.val_files} "
            f"vs checkpoint {val_files}"
        )
    if sorted(data.test_files) != sorted(ckpt.get("test_files") or []):
        raise SystemExit(
            f"split mismatch: rebuilt test {data.test_files} "
            f"vs checkpoint {ckpt.get('test_files')}"
        )
    print(f"Rebuilt split     : train {len(data.y_train)} / "
          f"val {len(data.y_val)} / test {len(data.y_test)} windows")
    print(f"Test files        : {data.test_files}")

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
    print(f"PyTorch test accuracy: {torch_acc:.4f}  ({len(y_test)} windows)")
    sample = X_test[:1]

    # ---------------- STEP 3: torch -> ONNX -------------------------------
    print()
    print("=" * 62)
    print(" STEP 3/8  torch -> ONNX (opset 17)")
    print("=" * 62)
    onnx_path = onnx_dir / "stage1_cnn.onnx"
    torch.onnx.export(
        model, torch.from_numpy(sample), str(onnx_path),
        input_names=["input"], output_names=["output"],
        opset_version=17, do_constant_folding=True,
        dynamic_axes=None, verbose=False, dynamo=False,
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

    # ---------------- STEP 5: ONNX -> TFLite -----------------------------
    print()
    print("=" * 62)
    print(" STEP 5/8  ONNX -> TFLite (onnx2tf)")
    print("=" * 62)
    if saved_dir.exists():
        shutil.rmtree(saved_dir)
    onnx2tf_exe = Path(sys.executable).parent / "onnx2tf"
    if not Path(onnx2tf_exe).exists():
        raise SystemExit(f"onnx2tf not found next to interpreter ({onnx2tf_exe}).")
    cmd = [str(onnx2tf_exe), "-i", str(onnx_path), "-o", str(saved_dir),
           "-nuo", "-kat", "input", "--non_verbose",
           # onnx2tf >= 2.5 (with TF >= 2.20 / Keras 3) defaults to a
           # flatbuffer-direct path that emits ONLY *.tflite and skips the
           # SavedModel entirely. Step 7 quantises via
           # TFLiteConverter.from_saved_model, so without this flag the run
           # dies with "SavedModel file does not exist ... saved_model.pb".
           "-fdosm"]
    print("Running onnx2tf ...")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout[-3000:])
        print(proc.stderr[-3000:])
        raise SystemExit("onnx2tf failed.")

    produced = sorted(saved_dir.glob("*.tflite"))
    print(f"onnx2tf produced: {[p.name for p in produced]}")
    # Step 7 needs a real SavedModel; fail here with a clear message rather
    # than deep inside the TF loader with a path-shaped error.
    if not (saved_dir / "saved_model.pb").exists():
        raise SystemExit(
            f"onnx2tf did not write a SavedModel to {saved_dir}. "
            "Step 7 (int8 quantisation) needs it. Check that the installed "
            "onnx2tf supports -fdosm (>= 2.5)."
        )
    # onnx2tf emits float16 AND float32. Take float32 explicitly - glob()[0]
    # silently picks float16 and adds avoidable error before quantisation.
    f32 = [p for p in produced if "float32" in p.name]
    if not f32:
        raise SystemExit(f"No float32 .tflite among {[p.name for p in produced]}")
    float_path = tflite_dir / "stage1_cnn_float32.tflite"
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

    if tf_shape == (1, n_channels, window):
        layout = "channels_first"
        def to_tf(a):
            return a
    elif tf_shape == (1, window, n_channels):
        layout = "channels_last"
        def to_tf(a):
            return np.transpose(a, (0, 2, 1))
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
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    int8_bytes = converter.convert()

    int8_path = tflite_dir / "stage1_cnn_int8.tflite"
    int8_path.write_bytes(int8_bytes)
    print(f"Wrote {int8_path.name} ({len(int8_bytes) / 1024:.1f} KB)")

    # ---------------- STEP 8: verify int8 + accuracy ---------------------
    print()
    print("=" * 62)
    print(" STEP 8/8  Verify int8 on the fold's held-out test set")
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
            f"int8 accuracy {int8_acc:.2%} below the {accuracy_floor:.0%} gate "
            "(use --skip-accuracy-gate to override)."
        )

    result = Stage1ExportResult(
        checkpoint=str(ckpt_path),
        float_path=str(float_path),
        int8_path=str(int8_path),
        float_kb=round(float_path.stat().st_size / 1024, 1),
        int8_kb=round(len(int8_bytes) / 1024, 1),
        n_parameters=n_params,
        onnx_max_diff=onnx_diff,
        float_max_diff=float_diff,
        int8_max_diff=int8_diff,
        torch_accuracy=torch_acc,
        int8_accuracy=int8_acc,
        n_test=int(len(y_test)),
        val_files=val_files,
        test_files=list(data.test_files),
        input_shape=list(tf_shape),
        input_scale=float(i_scale),
        input_zero_point=int(i_zero),
        output_scale=float(o_scale),
        output_zero_point=int(o_zero),
    )

    # ---- sidecar with everything the header scripts need ----
    from .two_stage_data import DEFAULT_POOR_THRESHOLD
    sidecar = {
        "stage": 1,
        "class_names": class_names,
        "feature_cols": feature_cols,
        "window_size": window,
        "n_channels": n_channels,
        "layout": layout,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "input_shape": list(tf_shape),
        "input_scale": float(i_scale),
        "input_zero_point": int(i_zero),
        "output_scale": float(o_scale),
        "output_zero_point": int(o_zero),
        # Carried into the header as AQ_POOR_N03_THRESHOLD so the device's
        # stage-2 cutoff is generated from the same constant the ML side
        # measured, rather than typed into C by hand.
        "poor_n03_threshold": float(DEFAULT_POOR_THRESHOLD),
        "metrics": asdict(result),
    }
    (tflite_dir / "stage1_model_params.json").write_text(
        json.dumps(sidecar, indent=2)
    )

    print()
    print("=" * 62)
    print(" STAGE-1 EXPORT COMPLETE")
    print("=" * 62)
    print(f"float32 : {float_path} ({result.float_kb} KB)")
    print(f"int8    : {int8_path} ({result.int8_kb} KB)")
    print(f"params  : {tflite_dir / 'stage1_model_params.json'}")
    return result


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Export the stage-1 CNN to int8 TFLite.")
    ap.add_argument("--checkpoint", default="ml/artifacts/stage1_ms_0.pt",
                    help="stage-1 .pt. Default is fold 0 of the mode-safe "
                         "retrain (the checkpoint behind the headline result).")
    ap.add_argument("--output-dir", default="ml/artifacts")
    ap.add_argument("--data-root", default="data/raw")
    ap.add_argument("--accuracy-floor", type=float, default=0.60)
    ap.add_argument("--skip-accuracy-gate", action="store_true")
    ap.add_argument("--test-shift", type=int, default=0,
                    help="fold index for --rotate-test (0-based).")
    ap.add_argument("--no-rotate-test", dest="rotate_test",
                    action="store_false",
                    help="use the non-rotated test draw instead.")
    a = ap.parse_args(argv)

    export(
        checkpoint_path=a.checkpoint,
        output_dir=a.output_dir,
        data_root=a.data_root,
        accuracy_floor=a.accuracy_floor,
        skip_accuracy_gate=a.skip_accuracy_gate,
        test_shift=a.test_shift,
        rotate_test=a.rotate_test,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
