# Inspection plots

Generated from a training run, so a result can be judged by eye instead of by a
single accuracy number. Reading a confusion matrix is how the good-class
collapse becomes obvious at a glance.

```bash
cd /mnt/f/All_AboutProject/air-quality-edge-ai
PY=/mnt/f/All_AboutProject/motor-health-edge-ai/venv_py312/bin/python
export PYTHONPATH=/mnt/f/All_AboutProject/air-quality-edge-ai

$PY -m ml.src.training.make_plots --all
```

PNGs are git-ignored (regenerable); this README is tracked.

---

## What each plot tells you

### `seeds.png` — read this one first

Left: test accuracy per seed, green = above 80%, red = below.
Right: per-class recall for every seed.

**This is the honest picture.** A single run means nothing here — the same
config has scored 27% and 93%. Look at the spread, not the best bar.

The right panel is where the failure shows up. Current state:

```
seed 0  good=0.89  moderate=1.00  poor=0.98   <- found the boundary
seed 1  good=0.00  moderate=1.00  poor=1.00   <- never found it
seed 2  good=0.20  moderate=1.00  poor=1.00
seed 3  good=0.07  moderate=1.00  poor=1.00
seed 4  good=0.93  moderate=1.00  poor=1.00   <- found it
```

A class whose bars span **0.00 to 0.93** is not "sometimes wrong" — the model
is either finding that class or not, and initialisation decides. `moderate` and
`poor` are flat at 1.00 in every seed, so they are fine.

### `confusion_seedN.png` — what the errors actually are

Two panels: raw counts, and row-normalised (recall).

```
[[  0, 67,  0],     good     -> all 67 predicted moderate
 [  0, 42,  0],     moderate -> all correct
 [  1, 40,  1]]     poor     -> mostly moderate
```

When every good window lands in one off-diagonal cell, that is collapse, not
noise. Compare across the seeds — good ones put most counts on the diagonal.

**Errors here are always between adjacent classes** (good<->moderate,
moderate<->poor). A good never gets called poor, which matches the physics:
the classes are severity levels, not distinct categories.

### `loss_seedN.png` — overfitting and where training stopped

Train (blue) vs validation (orange), best epoch marked. The final gap is
annotated.

- Val loss **rising** while train falls = overfitting; early stopping is doing
  its job.
- Best epoch **1** is a red flag: the model peaked immediately and got worse,
  meaning it is not learning anything generalizable from the validation files.
- A flat train loss around 1.10 = the model outputting uniform probability
  (ln 3 = 1.0986). It gave up.

### `separability.png` — why the model struggles

`n03` histograms for all recordings of each class, log scale, with the measured
cut points drawn in.

**This is a data plot, not a model plot.** If the class ranges overlap here, no
architecture or hyperparameter will fix it.

Current state — note the `OVERLAP` banner:

```
good       p05 155   median 252   p95 601   max 851
moderate   p05 675   median 1367  p95 3276  max 4083
```

`good` extends to 851, which is inside `moderate`'s range. The clean 26x gap
from the 3-file baseline (`good` max 418 vs `moderate` min 509) is gone, because
`good_4` and `good_5` were recorded at `n03` ~500 rather than ~200.

### `recordings.png` — was each session actually one scene?

One panel per class, one line per recording, `n03` over time (log scale).
Thin = raw sensor, thick = 5-minute rolling median.

Purpose: catch a recording where the scene changed partway through, which a
single label cannot describe.

**Reference shapes:**
- `moderate` **decays smoothly** — 3570 -> 873 over ~70 min. This is a room
  clearing. It is one continuous scene and correct data. An earlier version of
  the QC script flagged this as "drift" and would have had good recordings
  thrown away; do not repeat that.
- `good` is **flat** at its baseline.
- `poor` is **flat and high**, or spikes when a source is active.

A curve that jumps and stays at a new level is two scenes. A smooth monotonic
decay is not.

---

## Current status (5 files per class)

```
mean 79.23%   s.d. 14.32%   min 64.6%   max 97.7%
```

Up from 56.8% at 3 files/class. The remaining problem is the `good` class: it
has no clean signature because two of its five recordings sit at ~500 instead
of ~200. Record `good` sessions at `n03` median **under 250**, flat, and this
should tighten. Everything else — architecture, hyperparameters, window stride
— has already been ruled out.
