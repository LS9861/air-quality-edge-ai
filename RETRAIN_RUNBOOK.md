# Runbook: retraining after adding 2 more recordings per class

Nothing in the code needs to change. The pipeline discovers files by folder
glob, so dropping new CSVs into `data/raw/<label>/` is the entire "config".

Target: **5 files per class** (currently 3).

---

## Step 0 — record the data (on the board, not WSL)

The board is currently in **inference** mode. Switch it to collection:

```bash
cd /mnt/f/All_AboutProject/air-quality-edge-ai/firmware/src
mv main.cpp main.cpp.disabled
mv raw_data_collection.cpp.disabled raw_data_collection.cpp
cd .. && pio run -t upload
```

Then, per session:

```bash
cd /mnt/f/All_AboutProject/air-quality-edge-ai/logger
python session_logger.py good4      # then good5, moderate4, moderate5, poor4, poor5
```

Read the recording rules in `PROGRESS.md` §8 first. The three that bite:
- **Label follows the air, not the intent.** Check `n03` live while recording.
- **Scene constant for the whole run.** 70 min minimum.
- **MQ-135 warm-up 15-30 min** after power-on.

When done, switch back to inference:

```bash
cd /mnt/f/All_AboutProject/air-quality-edge-ai/firmware/src
mv raw_data_collection.cpp raw_data_collection.cpp.disabled
mv main.cpp.disabled main.cpp
cd .. && pio run -t upload
```

---

## Step 1 — environment (once per shell)

```bash
cd /mnt/f/All_AboutProject/air-quality-edge-ai
PY=/mnt/f/All_AboutProject/motor-health-edge-ai/venv_py312/bin/python
export PYTHONPATH=/mnt/f/All_AboutProject/air-quality-edge-ai
```

`PYTHONPATH` is only needed for the `ml/tests/*.py` scripts. The `-m` module
form below sets it implicitly.

---

## Step 2 — verify the new files before training on them

```bash
$PY -m ml.src.training.check_recordings --data-root data/raw
```

**Do not skip this.** It has caught mislabelled recordings twice, and a
truncated one once. It prints per-file rows, minutes, `n03` percentiles and
whether the shape is `flat` / `decay` / `mixed`, and flags any file whose
median is implausible for its label.

Check the `n03` values land in their class ranges:

| class | `n03` p05 - p95 |
|---|---|
| good | 147 - 280 |
| moderate | 632 - 3372 |
| poor | 7249 - 16545 |

Aborted recordings are now rejected automatically (under 300 rows), but check
the warning it prints - a stub that slipped through used to land in the
validation split and decide early stopping on meaningless rows.

Also confirm the split is not weird:

```bash
$PY ml/tests/test_split_5files.py
```

Expect `3 train / 1 val / 1 test` per class.

---

## Step 3 — train

One command does the sweep and the plots:

```bash
bash ml/scripts/retrain.sh
```

Or by hand:

```bash
$PY -m ml.src.training.cnn_train --data-root data/raw --split-by-file \
    --lr 3e-4 --patience 30 --epochs 120 --seed 0
```

**Then run seeds 1-4 as well.** A single seed is meaningless here — the same
config has produced 27% and 93%. You want the mean and spread:

```bash
for s in 1 2 3 4; do
  $PY -m ml.src.training.cnn_train --data-root data/raw --split-by-file \
      --lr 3e-4 --patience 30 --epochs 120 --seed $s
done
```

The question this answers: does the spread collapse? Framing was
**56.8% +/- 20.5%** at 3 files and **79.2% +/- 14.3%** at 5. If more clean
`good` data works, the `good` recall bars in `ml/plots/seeds.png` should stop
reaching 0.00.

---

## Step 3b — look at the plots

```bash
$PY -m ml.src.training.make_plots --all
```

Open `ml/plots/README.md` for what each one means. Short version:

| plot | question it answers |
|---|---|
| `seeds.png` | is accuracy stable, and which class collapses? |
| `confusion_seedN.png` | what are the errors, and are they one-directional? |
| `loss_seedN.png` | overfitting? did training peak immediately? |
| `separability.png` | **can** these classes be separated at all? |
| `recordings.png` | was each recording one scene, or did it change? |

`separability.png` is the one to check before blaming the model — if the class
ranges overlap there, no architecture will fix it.

---

## Step 4 — export (only after you like the seeds)

```bash
$PY -m ml.src.training.export_tflite --data-root data/raw --split-by-file
```

Takes ~90 s and prints nothing while working. Not a hang.

`--split-by-file` **must** match the training run, or the int8 accuracy check
is computed against a different split and the number is meaningless.

There is an accuracy gate at 70%; if it trips, add `--skip-accuracy-gate`
only if you knowingly accept a weaker model.

---

## Step 5 — audit the flatbuffer

```bash
$PY -m ml.src.training.inspect_tflite \
    --path ml/artifacts/tflite/air_quality_cnn_int8.tflite
```

Must show 7 ops, all in the TFLM whitelist:
`TRANSPOSE, RESHAPE, CONV_2D x2, MAX_POOL_2D x2, AVERAGE_POOL_2D,
FULLY_CONNECTED`. Note the input/output quantisation scale + zero point —
they change with the data.

---

## Step 6 — regenerate the C headers

```bash
$PY -m ml.src.training.generate_model_header \
    --tflite ml/artifacts/tflite/air_quality_cnn_int8.tflite \
    --out firmware/include/aq_model_data.h

$PY -m ml.src.training.generate_norm_params \
    --params ml/artifacts/tflite/model_params.json \
    --out firmware/include/aq_norm_params.h
```

Both headers are git-ignored — always regenerate, never hand-edit.

---

## Step 7 — build and flash

```bash
cd /mnt/f/All_AboutProject/air-quality-edge-ai/firmware
pio run -t upload
```

If it fails with `No serial data received`, the port is busy (a leftover
monitor or logger), or the baud is wrong. `upload_speed = 115200` is already
set in `platformio.ini`. Close anything else holding the port and retry.

**Read the boot log.** It reports the arena actually used:

```
# [ml] model loaded: <bytes>, arena <used>/8192 B, input 15x50
```

If `used` is close to 8192, raise `kTensorArenaSize` in `aq_model.cpp`. It
was 32 KB by blind guess once; don't repeat that.

---

## What to expect

Honest baseline before this:

```
single run (seed 0)        92.95%          <- lucky
5 seeds                    56.8% +/- 20.5%
```

Success looks like: **mean accuracy up, spread down**. Not a higher best seed.

If the spread stays ~20% with 5 files per class, then file count was not the
bottleneck and the next suspects are label quality (the `poor` recordings have
some `n03` near 79, i.e. source inactive) and window length (100 s is long).
