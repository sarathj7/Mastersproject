"""Summary figures for the report (static PNGs, light background).

  results/plots/accuracy_vs_alpha.png      test accuracy, Task 1 vs Task 2, with chance levels
  results/plots/psnr_vs_alpha.png          test PSNR
  results/plots/ssim_vs_alpha.png          test SSIM
  results/plots/overfitting_gap_vs_alpha.png   train - test accuracy (overfitting analysis)
  results/plots/decoder_comparison_*.png   vehicle decoder vs animal decoder on both test sets
  results/plots/curves_task{1,2}_alpha_X.png   train vs validation curves per alpha

Alpha is drawn on evenly spaced categorical positions (as in Fig. 4 of the
paper) because the values are dense near 1."""
import csv
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE = "#257de0", "#f47230"          # validated categorical slots 1 and 2
TEXT, MUTED, GRID, AXIS = "#1f1f1f", "#6b6b6b", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2,
    "lines.markersize": 6, "savefig.dpi": 200,
})


def _read(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print("Saved", path)


def _alpha_axis(ax, alphas):
    ax.set_xticks(range(len(alphas)))
    ax.set_xticklabels(alphas, rotation=45)
    ax.set_xlabel("α  (0 = classification only, 1 = reconstruction only)")


def _vs_alpha(rows, metric, ylabel, path, chance=None, series=None):
    series = series or [("task1", "Task 1: vehicles (4 classes)", BLUE),
                        ("task2", "Task 2: animals (6 classes), frozen Task 1 encoder", ORANGE)]
    alphas = sorted({r["alpha"] for r in rows}, key=float)
    if not alphas:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    for task, label, color in series:
        pts = {r["alpha"]: float(r[metric]) for r in rows if r["task"] == task}
        xs = [i for i, a in enumerate(alphas) if a in pts]
        ax.plot(xs, [pts[alphas[i]] for i in xs], "-o", color=color, label=label)
    if chance:
        for value, text, color in chance:
            ax.axhline(value, color=color, linestyle=":", linewidth=1.2)
            ax.text(len(alphas) - 1, value, text, color=MUTED, ha="right", va="bottom", fontsize=8)
    _alpha_axis(ax, alphas)
    ax.set_ylabel(ylabel)
    ax.legend(loc="best")
    _save(fig, path)


def plot_summary(results_dir, out):
    rows = _read(os.path.join(results_dir, "summary.csv"))
    test = [r for r in rows if r["split"] == "test"]
    if not test:
        print("No summary.csv yet.")
        return
    _vs_alpha(test, "accuracy", "Test classification accuracy (%)",
              os.path.join(out, "accuracy_vs_alpha.png"),
              chance=[(25.0, "chance, 4 classes", BLUE), (100 / 6, "chance, 6 classes", ORANGE)])
    _vs_alpha(test, "psnr", "Test PSNR (dB)", os.path.join(out, "psnr_vs_alpha.png"))
    _vs_alpha(test, "ssim", "Test SSIM", os.path.join(out, "ssim_vs_alpha.png"))

    # overfitting: train accuracy minus test accuracy, per task
    gap_rows = []
    for task in ("task1", "task2"):
        for a in {r["alpha"] for r in rows if r["task"] == task}:
            tr = [r for r in rows if r["task"] == task and r["alpha"] == a and r["split"] == "train"]
            te = [r for r in rows if r["task"] == task and r["alpha"] == a and r["split"] == "test"]
            if tr and te:
                gap_rows.append({"task": task, "alpha": a,
                                 "gap": float(tr[0]["accuracy"]) - float(te[0]["accuracy"])})
    _vs_alpha(gap_rows, "gap", "Train − test accuracy (percentage points)",
              os.path.join(out, "overfitting_gap_vs_alpha.png"))


def plot_decoder_comparison(results_dir, out):
    rows = _read(os.path.join(results_dir, "decoder_comparison.csv"))
    if not rows:
        return
    for metric, ylabel in (("psnr", "PSNR (dB)"), ("ssim", "SSIM"), ("mse", "MSE")):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        for ax, dataset in zip(axes, ("vehicle", "animal")):
            sub = sorted([r for r in rows if r["dataset"] == dataset], key=lambda r: float(r["alpha"]))
            alphas = [r["alpha"] for r in sub]
            ax.plot(range(len(sub)), [float(r[f"decoder1_{metric}"]) for r in sub], "-o",
                    color=BLUE, label="Decoder 1 (trained on vehicles)")
            ax.plot(range(len(sub)), [float(r[f"decoder2_{metric}"]) for r in sub], "-s",
                    color=ORANGE, label="Decoder 2 (trained on animals)")
            _alpha_axis(ax, alphas)
            ax.set_title(f"{dataset.capitalize()} test images", color=TEXT, fontsize=10)
        axes[0].set_ylabel(ylabel)
        axes[0].legend(loc="best")
        _save(fig, os.path.join(out, f"decoder_comparison_{metric}.png"))


def plot_curves(results_dir, out):
    for path in sorted(glob.glob(os.path.join(results_dir, "history_task*_alpha_*.csv"))):
        rows = _read(path)
        if not rows:
            continue
        name = os.path.splitext(os.path.basename(path))[0].replace("history_", "curves_")
        x = list(range(1, len(rows) + 1))
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
        for ax, key, ylabel in zip(axes, ("accuracy", "cls_loss", "rec_loss"),
                                   ("Accuracy (%)", "Classification loss (CE)", "Reconstruction loss")):
            ax.plot(x, [float(r[f"train_{key}"]) for r in rows], color=BLUE, label="Train (augmented)")
            ax.plot(x, [float(r[f"val_{key}"]) for r in rows], color=ORANGE, label="Validation")
            phases = [r["phase"] for r in rows]
            for i in range(1, len(phases)):
                if phases[i] != phases[i - 1]:
                    ax.axvline(i + 0.5, color=MUTED, linestyle="--", linewidth=1)
                    ax.text(i + 0.5, ax.get_ylim()[1], " phase B: decoders only", color=MUTED,
                            fontsize=7, va="top")
            ax.set_xlabel("Epoch")
            ax.set_ylabel(ylabel)
        axes[0].legend(loc="best")
        fig.suptitle(f"{rows[0]['task'].replace('task', 'Task ')}, α = {rows[0]['alpha']}",
                     color=TEXT, fontsize=11)
        _save(fig, os.path.join(out, name + ".png"))


def make_all_plots(results_dir):
    out = os.path.join(results_dir, "plots")
    os.makedirs(out, exist_ok=True)
    plot_summary(results_dir, out)
    plot_decoder_comparison(results_dir, out)
    plot_curves(results_dir, out)


if __name__ == "__main__":
    make_all_plots(sys.argv[1] if len(sys.argv) > 1 else "./results")
