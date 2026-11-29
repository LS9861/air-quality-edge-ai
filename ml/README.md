# ML Pipeline (generic, data-agnostic)

> **Read this first — there are two paths in this folder.**
>
> - **The deployed model is the two-stage 1D-CNN** in
>   `ml/src/training/` (good / not-good, then an n03 threshold for
>   moderate / poor). That is what runs on the ESP32-C3.
>   **The end-to-end procedure for it is `docs/PROJECT_MANUAL.pdf` §7.**
> - **The `run_pipeline.py` path documented below is the sklearn
>   baseline** (RandomForest / logistic regression / SVM). It is kept as a
>   comparison point and for generic datasets. It is **not** what is
>   deployed, and running it does **not** produce the air-quality model.
>
> Both paths share `preprocess.py` (cleaning + 50-row windowing + the 15
> channel order) and `dataset.py`. **Preprocess is a library, not a
> command** — it runs inside training on either path. See
> `docs/PROJECT_MANUAL.pdf` §7.0 for the stage-to-file map.

A reusable training pipeline that works on **any** dataset laid out as:

```
<data_root>/
  <label_1>/*.csv
  <label_2>/*.csv
  ...
```

Each **sub-folder name is a class label**; every `.csv` inside is one recording
belonging to that label. The pipeline auto-discovers labels, counts samples,
selects numeric features automatically, chops recordings into sliding windows,
trains a classifier, and saves the model. Nothing is hardcoded to air quality.

## Install

```powershell
pip install -r ml/requirements.txt
```

## Quick start — sklearn baseline (with synthetic data)

```powershell
# 1. Generate dummy data (folder-per-label CSVs) to verify the pipeline
python -m ml.src.make_dummy_data --out data/dummy --labels good moderate poor

# 2. Run the full pipeline end-to-end
python ml/run_pipeline.py --data-root data/dummy
```

## Run on your real data (sklearn baseline)

Your recordings live in `data/raw/<label>/` (`good`, `moderate`, `poor`):

```powershell
python ml/run_pipeline.py --data-root data/raw
```

## Options

| Flag | Default | Meaning |
|------|---------|---------|
| `--data-root` | `data/raw` | Folder containing `<label>/` sub-folders |
| `--output-dir` | `ml/artifacts` | Where model + metadata are saved |
| `--window-size` | `50` | Rows per window (use `0` = whole file as one sample) |
| `--stride` | `50` | Step between windows (smaller = more overlapping samples) |
| `--model` | `random_forest` | `random_forest` \| `logistic_regression` \| `svm` |
| `--test-size` | `0.25` | Fraction held out for evaluation |
| `--split-by-file` | off | Hold out **whole recordings** for an honest estimate (needs ≥2 files/class) |

## Honest evaluation: `--split-by-file`

By default the split is **per window**. When a class has a single recording,
train and test windows come from the *same* session, so accuracy is inflated and
meaningless. Use `--split-by-file` to hold out entire recordings:

```powershell
python ml/run_pipeline.py --data-root data/raw --split-by-file
```

Rules of the file-level split (implemented in `src/split.py`, tested in
`tests/test_split.py`):

- No recording ever appears on both sides of the split.
- Each class keeps at least one recording in train; never more than half the
  class's files move to test, so the split stays balanced even at extreme
  `--test-size`.
- A class with only **one** recording cannot be file-split — the pipeline stops
  with a clear error and tells you to collect more sessions.
- The run prints the exact train/test files, so a held-out session that gets
  misclassified is easy to trace.

⚠️ **Rule of thumb:** this pipeline is only trustworthy once you have **2–3
recordings per class**. Until then, treat any accuracy number as a mechanics
check, not a result.


## The deployable path (THIS is the deployed model): 1D-CNN (`ml/src/training/`)

The RandomForest above **cannot run on the ESP32**. TFLite Micro has no
decision-tree operator, and scikit-learn has no TFLite export path, so the
forest is a laptop-only model. `ml/src/training/` is the deployable path: a
small 1D-CNN in PyTorch that exports to TFLite exactly like
`motor-health-edge-ai`.

```
dataset.load_all()  ->  clean()  ->  select_feature_columns()
  ->  build_windows_with_source()  ->  split (file | window)
  ->  (n, window*f)  --reshape-->  (n, channels, window)
  ->  per-channel normalise (stats from TRAIN only)
  ->  AirQualityCNN1D  ->  .pt checkpoint + metrics.json
```

| File | Role |
|---|---|
| `training/model.py` | `AirQualityCNN1D` — 2 conv blocks, global avg pool, linear. **1,363 params**, TFLM-legal ops only. |
| `training/cnn_dataset.py` | CSVs → normalised `(channels, timesteps)` tensors; reuses `split.py` so both pipelines split identically. |
| `training/cnn_train.py` | Adam + early stopping, honest evaluation, saves `.pt` + metrics JSON and the normalisation mean/std. |
| `training/export_tflite.py` | `.pt` → ONNX (opset 17) → onnx2tf → float32 TFLite → **int8** TFLite, every stage gated. |
| `training/inspect_tflite.py` | Confirms every op has a TFLM kernel; prints the firmware constants. |

```powershell
# self-test the network (shapes + parameter count, no data needed)
python -m ml.src.training.model

# train (honest: whole recordings held out)
python -m ml.src.training.cnn_train --data-root data/raw --split-by-file

# export to TFLite (needs tensorflow + onnx2tf; training does not)
python -m ml.src.training.export_tflite --data-root data/raw --split-by-file

# verify ops + dump firmware constants
python -m ml.src.training.inspect_tflite --path ml/artifacts/tflite/air_quality_cnn_int8.tflite
```

### Export chain — verified end-to-end

Measured on synthetic data (3 files/class, `--split-by-file`):

| Stage | Gate | Result |
|---|---|---|
| torch → ONNX | max abs diff vs PyTorch | `2.4e-07` |
| ONNX → float32 TFLite | max abs diff vs PyTorch | `2.4e-07` |
| float32 → int8 | test accuracy | **1.0000 vs 1.0000** (no loss) |
| size | `.tflite` bytes | **5.7 KB** int8 (8.2 KB float32) |

The int8 graph, read from the flatbuffer (1 subgraph, 9 operators):

```
TRANSPOSE → RESHAPE → CONV_2D → MAX_POOL_2D → CONV_2D → MAX_POOL_2D
         → RESHAPE → AVERAGE_POOL_2D → FULLY_CONNECTED
```

Every op has a TFLite Micro reference kernel. No `QUANTIZE`/`DEQUANTIZE` in the
graph, because the model is pure int8 in / int8 out.

Three conversion traps this script handles that a naive port would not:

1. **`onnx2tf` emits both `*_float16.tflite` and `*_float32.tflite`.** Taking
   `glob()[0]` silently quantizes from float16. `export_tflite.py` selects
   float32 explicitly; the error drops from `4.3e-05` to `1.5e-08`.
2. **The host interpreter reports a fake `DELEGATE` op** (its XNNPACK CPU
   delegate). It is not in the file the MCU reads. `inspect_tflite.py` parses
   the flatbuffer directly so the op list is what TFLM actually executes.
3. **`BuiltinOperator` in this TF build is neither an `IntEnum` nor exposes
   `Name()`**, so op ids are decoded through an explicit table.

⚠️ **The accuracy gate is only as honest as the split.** Export re-runs
`build_cnn_data` with the same flags, so `--split-by-file` must be passed to
*export* as well as *train*, otherwise the int8 accuracy check runs on a
leaky split and stops meaning anything.

### Status of the two paths

| | RandomForest (`run_pipeline.py`) | 1D-CNN (`training/`) |
|---|---|---|
| Runs on ESP32 | ❌ no export path | ✅ verified int8 TFLite |
| Honest split | ✅ `--split-by-file` | ✅ `--split-by-file` |
| Trains on current data | ✅ (meaningless) | ✅ (meaningless) |
| Real accuracy known | ❌ | ❌ — needs 2–3 files/class |

⚠️ **The CNN is not yet at the numbers stage.** Verified locally: with 3
synthetic files/class and `--split-by-file` it reaches 1.00 held-out accuracy
(the generator makes classes trivially separable). On the real data — one
recording per class — `--split-by-file` correctly refuses, and the leaky
window split reaches 1.00, which proves nothing. **Collect recordings first.**

Still to build (steps 6–7): `generate_model_header.py` (`.tflite` → C array)
and `generate_norm_params.py` (`mean`/`std` → C header), then firmware
inference with a rolling 50-sample buffer.


## How it works


1. **Discover** (`src/dataset.py`) — scans `data_root`, one label per sub-folder,
   counts files + rows per label, reads headers without loading everything.
2. **Preprocess** (`src/preprocess.py`) —
   - Replaces sentinel values (`-999`, `-1`) with NaN, imputes per-recording median.
   - Selects features = **all numeric columns minus `drop_columns`** (e.g. timestamp).
   - Slices each recording into sliding windows (approach B) so windows never span
     two files; flattens each `window_size × n_features` window into one vector.


3. **Train** (`src/train.py`) — splits (file- or window-level), `StandardScaler`
   + estimator, saves `model.joblib` plus metadata (feature order, class names,
   window params, split mode). Returns per-class recall and the held-out files.
4. **Evaluate** — prints accuracy, classification report, and confusion matrix.

## Genericity check

Run on labels that are *not* air-quality to confirm the code is data-agnostic:

```powershell
python -m ml.src.make_dummy_data --out data/dummy_x --labels apple orange banana
python ml/run_pipeline.py --data-root data/dummy_x
```

It discovers `apple/orange/banana`, windows, trains, and evaluates with no code
changes. (The toy generator gives these labels no distinct signal, so accuracy
≈ chance — which is exactly the honest result.)

## Config

Default settings live in `src/config.py` (`PipelineConfig`). Command-line flags
override them. For programmatic use:

```python
from ml.src.config import PipelineConfig
cfg = PipelineConfig(data_root="data/raw", window_size=50, model_type="svm")
cfg.resolve()
```

## Notes

- `window_size: null` (or `--window-size 0`) = whole-recording classification.
- Models/artifacts are git-ignored (`ml/artifacts/`); regenerate anytime.
- The saved metadata keeps feature order + window size for consistent inference.
