# ML Pipeline (generic, data-agnostic)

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

## Quick start (with synthetic data)

```powershell
# 1. Generate dummy data (folder-per-label CSVs) to verify the pipeline
python -m ml.src.make_dummy_data --out data/dummy --labels good moderate poor

# 2. Run the full pipeline end-to-end
python ml/run_pipeline.py --data-root data/dummy
```

## Run on your real data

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


## The deployable path: 1D-CNN (`ml/src/training/`)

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

```powershell
# self-test the network (shapes + parameter count, no data needed)
python -m ml.src.training.model

# train (honest: whole recordings held out)
python -m ml.src.training.cnn_train --data-root data/raw --split-by-file

# mechanics check only (leaky window split - number is NOT a result)
python -m ml.src.training.cnn_train --data-root data/raw --stride 25
```

Design notes worth knowing before tweaking:

- **Why the reshape exists.** `build_windows_with_source` flattens a window
  row-major (all features of t0, then t1, …). The CNN wants the transpose of
  that: `(n, channels, window)`. `cnn_dataset._flat_to_channels` does it.
- **`window_size` is baked in** via the pool chain; `_pooled = window_size // 4`.
  Global average pooling keeps the dense input at 16 regardless of window size,
  but the checkpoint still records the size it was trained on.
- **Normalisation lives outside the network** (mean/std saved to the
  checkpoint), so the firmware applies the same transform in C++. This is the
  same split of responsibility as motor-health.
- **Markers are honest by construction:** the training loop prints a leak
  warning for `--split-by-file` refusal or window splits, and reports
  `unseen_test_windows`.

### Status of the two paths

| | RandomForest (`run_pipeline.py`) | 1D-CNN (`training/cnn_train.py`) |
|---|---|---|
| Runs on ESP32 | ❌ no export path | ✅ TFLite-exportable (step 5) |
| Honest split | ✅ `--split-by-file` | ✅ `--split-by-file` |
| Trains on current data | ✅ (meaningless) | ✅ (meaningless) |
| Real accuracy known | ❌ | ❌ — needs 2–3 files/class |

⚠️ **The CNN is not yet at the numbers stage.** Verified locally: with 3
synthetic files/class and `--split-by-file` it reaches 1.00 held-out accuracy
(the generator makes classes trivially separable). On the real data — one
recording per class — `--split-by-file` correctly refuses, and the leaky
window split reaches 1.00, which proves nothing. **Collect recordings first.**

Still to build (steps 5–7): `export_tflite.py` (torch → ONNX opset 17 →
onnx2tf → int8), `generate_model_header.py`, `generate_norm_params.py`, and
firmware inference with a rolling 50-sample buffer.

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
