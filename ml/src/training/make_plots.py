"""Generate inspection plots for a training run.

Writes PNGs into `ml/plots/` so a run can be judged by eye instead of by a
single accuracy number. Reading a confusion matrix or a loss curve is how the
"moderate scene drift" mistake would have been caught immediately - and how
the good-class collapse becomes obvious at a glance.

Usage:
    python -m ml.src.training.make_plots --metrics ml/artifacts/air_quality_cnn_metrics.json
    python -m ml.src.training.make_plots --all          # every run in the sweep

Plots produced:
    confusion_<run>.png     confusion matrix, counts + row-normalised recall
    loss_<run>.png          train/val loss per epoch, best epoch marked
    seeds_<run>.png         accuracy per seed + per-class recall spread
    separability.png        n03 distribution per class, with the cut points
    recordings.png          one panel per class: n03 over time for every file
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CLASS_COLORS = {"good": "#2e7d32", "moderate": "#f9a825", "poor": "#c62828"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Plots for a training run.")
    p.add_argument("--metrics", default="ml/artifacts/air_quality_cnn_metrics.json")
    p.add_argument("--plots-dir", default="ml/plots")
    p.add_argument("--data-root", default="data/raw")
    p.add_argument("--sweep", default="ml/artifacts/seed_sweep.txt")
    p.add_argument("--all", action="store_true",
                   help="Also plot every metrics_*.json found next to --metrics")
    p.add_argument("--no-data", action="store_true",
                   help="Skip the plots that read recordings")
    return p.parse_args(argv)


# ---------------------------------------------------------------- confusion

def plot_confusion(metrics: dict, out_path: str) -> None:
    classes = metrics["class_names"]
    conf = np.asarray(metrics["confusion"], dtype=float)
    acc = metrics.get("accuracy", float("nan"))

    recall = conf / np.maximum(conf.sum(axis=1, keepdims=True), 1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))

    for ax, data, title, fmt in (
        (axes[0], conf, "Counts", "{:.0f}"),
        (axes[1], recall, "Row-normalised (recall)", "{:.2f}"),
    ):
        im = ax.imshow(data, cmap="Blues", vmin=0,
                       vmax=(data.max() if data.max() > 0 else 1))
        ax.set_xticks(range(len(classes)))
        ax.set_yticks(range(len(classes)))
        ax.set_xticklabels(classes)
        ax.set_yticklabels(classes)
        ax.set_xlabel("predicted")
        ax.set_ylabel("actual")
        ax.set_title(title)

        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                v = data[i, j]
                ax.text(j, i, fmt.format(v), ha="center", va="center",
                        color="white" if v > data.max() * 0.6 else "black",
                        fontsize=12)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(f"Confusion - accuracy {acc * 100:.2f}%  "
                 f"({metrics.get('n_test', '?')} held-out windows)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f" wrote {out_path}")


# --------------------------------------------------------------------- loss

def plot_loss(metrics: dict, out_path: str) -> None:
    hist = metrics.get("epoch_metrics") or []
    if not hist:
        print(f" skip {out_path}: no epoch_metrics")
        return

    ep = [h["epoch"] for h in hist]
    tr = [h["train_loss"] for h in hist]
    va = [h.get("val_loss") for h in hist]
    best = metrics.get("best_epoch")

    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.plot(ep, tr, label="train", lw=2, color="#1565c0")
    if any(v is not None for v in va):
        ax.plot(ep, va, label="validation", lw=2, color="#ef6c00")
    if best is not None:
        ax.axvline(best, ls="--", color="grey", lw=1,
                   label=f"best epoch {best}")

    ax.set_xlabel("epoch")
    ax.set_ylabel("cross-entropy loss")
    ax.set_title("Training / validation loss")
    ax.grid(alpha=0.3)
    ax.legend()

    # A widening train/val gap is overfitting - worth seeing, not just reading
    # about in a log. Annotate it instead of leaving the reader to estimate.
    if any(v is not None for v in va) and len(ep) > 5:
        gap = va[-1] - tr[-1]
        ax.text(0.99, 0.02, f"final gap {gap:+.2f}",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=9, color="#b71c1c" if gap > 0.5 else "#555555")

    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f" wrote {out_path}")


# -------------------------------------------------------------------- seeds

def parse_sweep(path: str) -> List[Dict]:
    """Read seed_sweep.txt -> [{seed, acc, recall:{cls:val}}, ...]."""
    if not os.path.exists(path):
        return []
    runs, cur = [], None
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line.startswith("=== seed"):
                if cur:
                    runs.append(cur)
                cur = {"seed": int(line.replace("===", "").split()[1]),
                       "acc": None, "recall": {}}
            elif cur and line.startswith("Accuracy:"):
                cur["acc"] = float(line.split()[1])
            elif cur and line.startswith("Per-class recall:"):
                for part in line.split(":", 1)[1].split(","):
                    k, v = part.strip().split("=")
                    cur["recall"][k] = float(v)
    if cur:
        runs.append(cur)
    return [r for r in runs if r["acc"] is not None]


def plot_seeds(runs: List[Dict], out_path: str) -> None:
    if not runs:
        print(f" skip {out_path}: no sweep data")
        return

    seeds = [r["seed"] for r in runs]
    accs = np.array([r["acc"] for r in runs])
    mean, std = accs.mean(), accs.std()

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3),
                             gridspec_kw={"width_ratios": [1.15, 1]})

    ax = axes[0]
    bars = ax.bar([str(s) for s in seeds], accs * 100,
                  color=["#2e7d32" if a >= 0.8 else "#c62828" for a in accs],
                  edgecolor="black", lw=0.5)
    ax.axhline(mean * 100, ls="--", color="#1565c0", lw=1.5,
               label=f"mean {mean * 100:.1f}%")
    ax.fill_between([-0.5, len(seeds) - 0.5],
                    (mean - std) * 100, (mean + std) * 100,
                    color="#1565c0", alpha=0.12, label=f"+/-1 std ({std * 100:.1f})")
    for b, a in zip(bars, accs):
        ax.text(b.get_x() + b.get_width() / 2, a * 100 + 1.5,
                f"{a * 100:.0f}", ha="center", fontsize=9)
    ax.set_xlim(-0.5, len(seeds) - 0.5)
    ax.set_ylim(0, 105)
    ax.set_xlabel("seed")
    ax.set_ylabel("test accuracy (%)")
    ax.set_title(f"Accuracy per seed - mean {mean * 100:.1f}% "
                 f"s.d. {std * 100:.1f}%")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8, loc="lower right")

    # Per-class recall across seeds: this is what shows the collapse. A class
    # whose bars include 0 and 0.9 is not "sometimes wrong", it is unfound.
    ax = axes[1]
    classes = list(runs[0]["recall"].keys())
    width = 0.8 / max(len(seeds), 1)
    xs = np.arange(len(classes))
    for i, r in enumerate(runs):
        vals = [r["recall"].get(c, np.nan) * 100 for c in classes]
        ax.bar(xs + i * width - 0.4, vals, width, label=f"seed {r['seed']}")
    ax.set_xticks(xs)
    ax.set_xticklabels(classes)
    ax.set_ylim(0, 105)
    ax.set_ylabel("recall (%)")
    ax.set_title("Per-class recall across seeds")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=7, ncol=2, loc="lower right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f" wrote {out_path}")


# ----------------------------------------------------------- separability

def plot_separability(data_root: str, out_path: str) -> None:
    labels = sorted(
        d for d in os.listdir(data_root)
        if os.path.isdir(os.path.join(data_root, d)) and not d.startswith("_")
    )
    series = {}
    for lbl in labels:
        vals = []
        for path in sorted(glob.glob(os.path.join(data_root, lbl, "*.csv"))):
            df = pd.read_csv(path)
            df.columns = [c.strip() for c in df.columns]
            vals.append(pd.to_numeric(df["n03"], errors="coerce").dropna().to_numpy())
        if vals:
            series[lbl] = np.concatenate(vals)

    if not series:
        print(f" skip {out_path}: no recordings")
        return

    fig, ax = plt.subplots(figsize=(9.5, 4.6))

    # Log scale: the classes differ by orders of magnitude, so a linear axis
    # would squash good and moderate into one blob at the left.
    bins = np.logspace(1.5, np.log10(max(v.max() for v in series.values()) + 1),
                       60)
    for lbl, v in series.items():
        ax.hist(np.clip(v, 1, None), bins=bins,
                color=CLASS_COLORS.get(lbl, None), alpha=0.55, label=lbl)
    ax.set_xscale("log")
    ax.set_xlabel("n03 - particles >= 0.3 um per 0.1 L (log scale)")
    ax.set_ylabel("samples")
    ax.set_title("Class separability on n03 (all recordings pooled)")
    ax.legend()
    ax.grid(alpha=0.3)

    # Mark the measured cut points so the overlap is impossible to miss.
    counts = {lbl: v for lbl, v in series.items() if lbl in ("good", "moderate", "poor")}
    if len(counts) == 3:
        g_hi = np.percentile(counts["good"], 95)
        m_lo = np.percentile(counts["moderate"], 5)
        m_hi = np.percentile(counts["moderate"], 95)
        p_lo = np.percentile(counts["poor"], 5)
        for val, txt in (((g_hi + m_lo) / 2, "good|moderate"),
                         ((m_hi + p_lo) / 2, "moderate|poor")):
            ax.axvline(val, ls="--", color="black", lw=1.2)
            ax.text(val, ax.get_ylim()[1] * 0.92, f" {txt}\n {val:.0f}",
                    fontsize=8, va="top")
        if m_lo <= g_hi:
            ax.text(0.5, 0.99,
                    f"OVERLAP: good p95 ({g_hi:.0f}) >= moderate p05 ({m_lo:.0f})",
                    transform=ax.transAxes, ha="center", va="top",
                    fontsize=9, color="#b71c1c", weight="bold")

    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f" wrote {out_path}")


# ------------------------------------------------------------ recordings

def plot_recordings(data_root: str, out_path: str) -> None:
    labels = sorted(
        d for d in os.listdir(data_root)
        if os.path.isdir(os.path.join(data_root, d)) and not d.startswith("_")
    )
    labels = [l for l in labels if os.listdir(os.path.join(data_root, l))]
    if not labels:
        print(f" skip {out_path}: no recordings")
        return

    fig, axes = plt.subplots(1, len(labels), figsize=(5.2 * len(labels), 4.0),
                             sharey=True, squeeze=False)
    axes = axes[0]

    for ax, lbl in zip(axes, labels):
        for path in sorted(glob.glob(os.path.join(data_root, lbl, "*.csv"))):
            df = pd.read_csv(path)
            df.columns = [c.strip() for c in df.columns]
            n = pd.to_numeric(df["n03"], errors="coerce")
            t = np.arange(len(n)) * 2 / 60.0  # minutes at 2 s sampling
            # Shade the whole trace, then draw the smoothed trend on top: the
            # trend is what the classifier sees, the raw is what the sensor did.
            ax.plot(t, n, alpha=0.18, lw=0.6, color=CLASS_COLORS.get(lbl, "C0"))
            ax.plot(t, n.rolling(150, min_periods=1, center=True).median(),
                    lw=1.6, label=os.path.basename(path)[:12])
        ax.set_yscale("log")
        ax.set_title(f"{lbl}")
        ax.set_xlabel("minutes")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6, ncol=2)

    axes[0].set_ylabel("n03 (log)")
    fig.suptitle("n03 over time, every recording (thin = raw, thick = trend)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f" wrote {out_path}")


# ------------------------------------------------------------------- main

def run_name(path: str) -> str:
    base = os.path.basename(path)
    return base.replace("air_quality_cnn_metrics", "run").replace(
        "_metrics.json", "").replace(".json", "")


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.plots_dir, exist_ok=True)

    targets = [args.metrics]
    if args.all:
        stem = os.path.dirname(args.metrics)
        targets = sorted(glob.glob(os.path.join(stem, "*metrics*.json")))

    for mpath in targets:
        if not os.path.exists(mpath):
            print(f" skip {mpath}: not found")
            continue
        with open(mpath, encoding="utf-8") as fh:
            metrics = json.load(fh)
        name = run_name(mpath)
        plot_confusion(metrics, os.path.join(args.plots_dir,
                                             f"confusion_{name}.png"))
        plot_loss(metrics, os.path.join(args.plots_dir, f"loss_{name}.png"))

    plot_seeds(parse_sweep(args.sweep),
               os.path.join(args.plots_dir, "seeds.png"))

    if not args.no_data:
        plot_separability(args.data_root,
                          os.path.join(args.plots_dir, "separability.png"))
        plot_recordings(args.data_root,
                        os.path.join(args.plots_dir, "recordings.png"))

    print(f"\nall plots in {args.plots_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
