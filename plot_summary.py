"""Summary figures for the report (static PNGs, light background).

  results/plots/accuracy_vs_alpha.png      test accuracy, Task 1 vs Task 2, with chance levels
  results/plots/psnr_vs_alpha.png          test PSNR
  results/plots/ssim_vs_alpha.png          test SSIM
  results/plots/overfitting_gap_vs_alpha.png   train - test accuracy (overfitting analysis)
  results/plots/classification_accuracy_train_test.png  train and test accuracy of
                                            every task in one figure
  results/plots/transfer_gain_vs_alpha.png  share of the gap between lower and upper
                                            bound that the transferred encoder closes
  results/transfer_summary.csv              the numbers behind that plot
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

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # validated categorical slots 1-3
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


MAIN_SERIES = [("task1", "Task 1: vehicles, own encoder", BLUE),
               ("task2", "Task 2: animals, frozen vehicle encoder (transfer)", ORANGE),
               ("upper_animal", "Upper bound: animals, encoder trained on animals", AQUA)]


def _vs_alpha(rows, metric, ylabel, path, series=MAIN_SERIES, refs=()):
    """refs: list of (value, label[, show_value]) drawn as dashed reference lines."""
    tasks = {t for t, _, _ in series}
    rows = [r for r in rows if r["task"] in tasks and r["alpha"] != "none"]
    alphas = sorted({r["alpha"] for r in rows}, key=float)
    if not alphas:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.2 + (0.6 if len(series) > 1 else 0)))
    for task, label, color in series:
        pts = {r["alpha"]: float(r[metric]) for r in rows if r["task"] == task}
        xs = [i for i, a in enumerate(alphas) if a in pts]
        if xs:
            ax.plot(xs, [pts[alphas[i]] for i in xs], "-o", color=color, label=label)
    for ref in refs:
        value, text = ref[0], ref[1]
        label = text if (len(ref) > 2 and not ref[2]) else f"{text}: {value:.3g}"
        ax.axhline(value, color=MUTED, linestyle=(0, (6, 4)), linewidth=1.5)
        ax.annotate(label, (len(alphas) - 1, value), xytext=(0, 3),
                    textcoords="offset points", color=MUTED, ha="right", va="bottom",
                    fontsize=8)
    _alpha_axis(ax, alphas)
    ax.set_ylabel(ylabel)
    if len(series) > 1:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=1, fontsize=8)
    _save(fig, path)


def _get(rows, task, split, alpha=None):
    for r in rows:
        if r["task"] == task and r["split"] == split and (alpha is None or r["alpha"] == alpha):
            return r
    return None


def plot_summary(results_dir, out):
    rows = _read(os.path.join(results_dir, "summary.csv"))
    test = [r for r in rows if r["split"] == "test"]
    if not test:
        print("No summary.csv yet.")
        return
    lower = _get(rows, "lower_random", "test")

    acc_refs = [(25.0, "chance, 4 vehicle classes"), (100 / 6, "chance, 6 animal classes")]
    if lower:
        acc_refs.append((float(lower["accuracy"]), "lower bound (random frozen encoder), animals"))
    _vs_alpha(test, "accuracy", "Test classification accuracy (%)",
              os.path.join(out, "accuracy_vs_alpha.png"), refs=acc_refs)
    for metric, ylabel in (("psnr", "Test PSNR (dB)"), ("ssim", "Test SSIM")):
        refs = [(float(lower[metric]), "lower bound (random encoder), animals")] if lower else []
        _vs_alpha(test, metric, ylabel, os.path.join(out, f"{metric}_vs_alpha.png"), refs=refs)

    # overfitting: train accuracy minus test accuracy
    gap_rows = []
    for task in ("task1", "task2", "upper_animal"):
        for a in {r["alpha"] for r in rows if r["task"] == task}:
            tr, te = _get(rows, task, "train", a), _get(rows, task, "test", a)
            if tr and te:
                gap_rows.append({"task": task, "alpha": a,
                                 "gap": float(tr["accuracy"]) - float(te["accuracy"])})
    _vs_alpha(gap_rows, "gap", "Train − test accuracy (percentage points)",
              os.path.join(out, "overfitting_gap_vs_alpha.png"))

    # Transfer gain for classification: (Task 2 - lower) / (ceiling - lower).
    # The ceiling is ONE fixed value: the best animal accuracy that an encoder trained
    # on animals reaches at ANY alpha. A same-alpha ceiling is not usable, because at
    # alpha >= 0.99 the animal-trained encoder itself collapses (it no longer learns
    # classification), which made the ratio exceed 100 %.
    # Reconstruction is reported as absolute numbers only: Task 2 and the upper bound
    # reconstruct equally well, and at alpha = 0 both are below the random encoder,
    # so a ratio would be meaningless there.
    if not lower:
        return
    uppers = [r for r in test if r["task"] == "upper_animal"]
    if not uppers:
        return
    best_up = max(uppers, key=lambda r: float(r["accuracy"]))
    ceiling, ceiling_alpha = float(best_up["accuracy"]), best_up["alpha"]
    lo = float(lower["accuracy"])
    transfer = []
    for a in sorted({r["alpha"] for r in test if r["task"] == "task2"}, key=float):
        t2, up = _get(rows, "task2", "test", a), _get(rows, "upper_animal", "test", a)
        mid = float(t2["accuracy"])
        transfer.append({
            "alpha": a,
            "lower_random_acc": lo,
            "task2_acc": mid,
            "upper_same_alpha_acc": float(up["accuracy"]) if up else float("nan"),
            "ceiling_acc": ceiling,
            "ceiling_from_alpha": ceiling_alpha,
            "gap_closed_percent": 100 * (mid - lo) / (ceiling - lo),
            "task2_psnr": float(t2["psnr"]),
            "upper_same_alpha_psnr": float(up["psnr"]) if up else float("nan"),
            "task2_ssim": float(t2["ssim"]),
            "upper_same_alpha_ssim": float(up["ssim"]) if up else float("nan"),
        })
    with open(os.path.join(results_dir, "transfer_summary.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(transfer[0].keys()))
        w.writeheader()
        w.writerows(transfer)
    series = [("transfer", "Task 2 classification accuracy", BLUE)]
    acc_rows = [{"task": "transfer", "alpha": r["alpha"], "v": r["gap_closed_percent"]}
                for r in transfer]
    _vs_alpha(acc_rows, "v", "Gap closed by vehicle encoder (%)",
              os.path.join(out, "transfer_gain_vs_alpha.png"), series=series,
              refs=[(0.0, f"lower: random frozen encoder ({lo:.1f} %)", False),
                    (100.0, f"upper: best animal-trained encoder, α = {ceiling_alpha} "
                            f"({ceiling:.1f} %)", False)])


def plot_accuracy_train_test(results_dir, out):
    """One figure with all classification accuracies: solid lines = test,
    dashed lines = train (clean images, no augmentation or dropout), so the
    level and the overfitting gap of every task are visible together."""
    rows = _read(os.path.join(results_dir, "summary.csv"))
    alphas = sorted({r["alpha"] for r in rows if r["task"] == "task1"}, key=float)
    if not alphas:
        return
    series = [("task1", "Task 1: vehicles, own encoder", BLUE),
              ("task2", "Task 2: animals, frozen vehicle encoder", ORANGE),
              ("upper_animal", "Upper bound: animals, encoder trained on animals", AQUA)]
    fig, ax = plt.subplots(figsize=(8, 5.4))
    xs = list(range(len(alphas)))
    for task, label, color in series:
        for split, style, marker, fill in (("test", "-", "o", color), ("train", (0, (5, 3)), "o", "white")):
            pts = [_get(rows, task, split, a) for a in alphas]
            if not all(pts):
                continue
            ax.plot(xs, [float(r["accuracy"]) for r in pts], linestyle=style, color=color,
                    marker=marker, markerfacecolor=fill, markeredgecolor=color,
                    linewidth=2 if split == "test" else 1.6,
                    label=f"{label}, {'test' if split == 'test' else 'train'}")
    refs = []
    lower = _get(rows, "lower_random", "test")
    if lower:
        refs.append((float(lower["accuracy"]), "lower bound: random frozen encoder, animals"))
    refs += [(25.0, "chance, 4 vehicle classes"), (100 / 6, "chance, 6 animal classes")]
    for value, text in refs:
        ax.axhline(value, color=MUTED, linestyle=":", linewidth=1.3)
        ax.annotate(f"{text}: {value:.1f} %", (len(alphas) - 1, value), xytext=(0, 3),
                    textcoords="offset points", color=MUTED, ha="right", va="bottom", fontsize=8)
    _alpha_axis(ax, alphas)
    ax.set_ylabel("Classification accuracy (%)")
    ax.set_ylim(10, 102)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, fontsize=8)
    _save(fig, os.path.join(out, "classification_accuracy_train_test.png"))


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
    for path in sorted(glob.glob(os.path.join(results_dir, "history_*.csv"))):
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
        names = {"task1": "Task 1 (vehicles)", "task2": "Task 2 (animals, transferred encoder)",
                 "upper_animal": "Upper bound (encoder trained on animals)",
                 "lower_random": "Lower bound (random frozen encoder)"}
        title = names.get(rows[0]["task"], rows[0]["task"])
        if rows[0]["alpha"] != "none":
            title += f", α = {rows[0]['alpha']}"
        fig.suptitle(title, color=TEXT, fontsize=11)
        _save(fig, os.path.join(out, name + ".png"))


def make_all_plots(results_dir):
    out = os.path.join(results_dir, "plots")
    os.makedirs(out, exist_ok=True)
    plot_summary(results_dir, out)
    plot_accuracy_train_test(results_dir, out)
    plot_decoder_comparison(results_dir, out)
    plot_curves(results_dir, out)


if __name__ == "__main__":
    make_all_plots(sys.argv[1] if len(sys.argv) > 1 else "./results")
