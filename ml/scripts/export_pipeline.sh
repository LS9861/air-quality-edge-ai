#!/usr/bin/env bash
# Stage-1 export pipeline: checkpoint -> int8 TFLite -> C headers -> verify.
#
# Run from the repo root:
#     bash ml/scripts/export_pipeline.sh
#     bash ml/scripts/export_pipeline.sh ml/artifacts/some_other_ckpt.pt
#
# Each step aborts the whole script on failure (set -e), because every later
# artifact is derived from the previous one and a half-built header is worse
# than no header.
set -euo pipefail

REPO=/mnt/f/All_AboutProject/air-quality-edge-ai
cd "$REPO"

PY="$REPO/venv_py312/bin/python"
CKPT="${1:-ml/artifacts/stage1_cv_good_7_wd3.pt}"
OUT_DIR=ml/artifacts
TFLITE="$OUT_DIR/tflite/stage1_cnn_int8.tflite"
SIDECAR="$OUT_DIR/tflite/stage1_model_params.json"

if [ ! -x "$PY" ]; then
    echo "ERROR: python not found at $PY" >&2
    echo "       (the venv lives inside this repo as venv_py312/)" >&2
    exit 1
fi
if [ ! -f "$CKPT" ]; then
    echo "ERROR: checkpoint not found: $CKPT" >&2
    exit 1
fi

step() { printf '\n\033[1m=== %s ===\033[0m\n' "$1"; }

step "0/6  environment"
"$PY" -c "import sys, tensorflow as tf, onnxruntime, torch; \
print('python', sys.version.split()[0]); print('tf', tf.__version__); \
print('torch', torch.__version__)"

step "1/6  export stage-1 -> int8 TFLite   (~90 s, quiet during onnx2tf)"
"$PY" -m ml.src.training.export_stage1 \
    --checkpoint "$CKPT" \
    --output-dir "$OUT_DIR" \
    --data-root data/raw

if [ ! -f "$TFLITE" ]; then
    echo "ERROR: export did not produce $TFLITE" >&2
    exit 1
fi
if [ ! -f "$SIDECAR" ]; then
    echo "ERROR: export did not produce $SIDECAR" >&2
    exit 1
fi

step "2/6  inspect flatbuffer (op whitelist + quant params)"
"$PY" -m ml.src.training.inspect_tflite --path "$TFLITE" --params "$SIDECAR"

step "3/6  guard: sidecar must carry poor_n03_threshold"
# generate_norm_params emits AQ_POOR_N03_THRESHOLD only if this key exists.
# Without it the firmware's stage-2 cutoff silently vanishes.
"$PY" - "$SIDECAR" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
missing = [k for k in ("poor_n03_threshold", "class_names", "feature_cols",
                       "mean", "std", "input_scale", "output_scale")
           if k not in d]
if missing:
    sys.exit(f"ERROR: sidecar missing keys {missing} - "
             "regenerate it with export_stage1.py")
if len(d["class_names"]) != 2:
    sys.exit(f"ERROR: expected 2 classes, got {d['class_names']}")
print(f"poor_n03_threshold = {d['poor_n03_threshold']}")
print(f"classes            = {d['class_names']}")
print(f"input  scale/zp    = {d['input_scale']:.6f} / {d['input_zero_point']}")
print(f"output scale/zp    = {d['output_scale']:.6f} / {d['output_zero_point']}")
PYEOF

step "4/6  regenerate C headers (git-ignored - never hand-edit)"
"$PY" -m ml.src.training.generate_model_header \
    --tflite "$TFLITE" \
    --out firmware/include/aq_model_data.h

"$PY" -m ml.src.training.generate_norm_params \
    --params "$SIDECAR" \
    --out firmware/include/aq_norm_params.h

step "4b/6 stage the versioned model inputs (CI builds from these)"
# The headers above are git-ignored and rebuilt by CI. These two files are the
# committed source of truth: the .tflite is the network, the JSON is its
# geometry/normalisation/threshold. Keeping them in firmware/models/ means a
# clean checkout can regenerate the headers and compile without ml/artifacts/.
cp "$TFLITE" firmware/models/stage1_cnn_int8.tflite
cp "$SIDECAR" firmware/models/stage1_model_params.json

step "5/6  verify firmware decision logic against PyTorch (want PASS 129/129)"
"$PY" -m ml.scripts.verify_firmware_logic

step "6/6  done - now build and flash"
cat <<'EOF'
Next:
    git add firmware/models/stage1_cnn_int8.tflite \
            firmware/models/stage1_model_params.json
    cd firmware && pio run -t upload --upload-port COM3

Then read the boot log. It reports the tensor arena actually used:
    # [ml] model loaded: <bytes>, arena <used>/8192 B, input 15x50
If <used> is close to 8192, raise kTensorArenaSize in aq_model.cpp.
EOF
