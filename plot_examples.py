"""Example reconstructions: original test images and what the receiver rebuilds
for several alpha values, through the AWGN channel with a fixed noise seed.

  python plot_examples.py                              # defaults below
  python plot_examples.py --alphas 0 0.3 0.75 1 --checkpoint-dir ./checkpoints

Writes results/plots/reconstruction_examples_vehicles.png (Task 1 models on
vehicle test images) and reconstruction_examples_animals.png (Task 2 models:
frozen vehicle encoder + animal decoder, on animal test images)."""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from config import Config, alpha_tag
from data import TASK_LABELS, _load_cifar, _subset
from models import SemanticCommModel

TEXT, MUTED = "#1f1f1f", "#6b6b6b"
NAMES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def pick_images(images, labels, kind, per_class):
    """The first `per_class` test images of every class, in class order."""
    idx = []
    for new in range(len(TASK_LABELS[kind])):
        idx += (labels == new).nonzero().flatten()[:per_class].tolist()
    return images[idx], labels[idx]


def load_model(path, num_classes, device):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    cfg = Config()
    for k, v in ckpt.get("config", {}).items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    model = SemanticCommModel(cfg, num_classes).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    return model.eval(), cfg


@torch.no_grad()
def make_grid(kind, alphas, args, device):
    images, labels = _subset(*_load_cifar(args.data_root, False), kind)
    x_u8, y = pick_images(images, labels, kind, 2 if kind == "vehicle" else 1)
    x = x_u8.float().div(255).to(device)
    prefix, n_cls = ("task1_vehicle", 4) if kind == "vehicle" else ("task2_animal", 6)
    rows = [("Original", x, None)]
    for a in alphas:
        model, cfg = load_model(os.path.join(args.checkpoint_dir, f"{prefix}_alpha_{alpha_tag(a)}.pt"),
                                n_cls, device)
        g = torch.Generator(device=device); g.manual_seed(cfg.eval_noise_seed)
        rec, logits = model(x, generator=g)
        mse = (rec - x).pow(2).flatten(1).mean(1)
        psnr = (10 * torch.log10(1 / mse)).mean().item()
        rows.append((f"α = {a:g}\n{psnr:.1f} dB", rec, logits.argmax(1)))

    n = x.size(0)
    fig, axes = plt.subplots(len(rows), n, figsize=(1.35 * n + 1.4, 1.45 * len(rows)))
    allowed = TASK_LABELS[kind]
    for r, (label, imgs, pred) in enumerate(rows):
        for c in range(n):
            ax = axes[r, c]
            ax.imshow(imgs[c].permute(1, 2, 0).clamp(0, 1).cpu().numpy(), interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(NAMES[allowed[y[c]]], fontsize=8, color=TEXT)
            if pred is not None:
                ok = pred[c].item() == y[c].item()
                ax.set_xlabel(("✓ " if ok else "✗ ") + NAMES[allowed[pred[c]]],
                              fontsize=7, color=TEXT if ok else "#b4491a")
        axes[r, 0].set_ylabel(label, rotation=0, ha="right", va="center", fontsize=9,
                              color=TEXT, labelpad=10)
    title = ("Task 1: vehicle test images, own encoder" if kind == "vehicle"
             else "Task 2: animal test images, frozen vehicle encoder + animal decoder")
    fig.suptitle(title + " (label under each image = predicted class)", fontsize=10, color=TEXT)
    fig.tight_layout()
    out = os.path.join(args.results_dir, "plots", f"reconstruction_examples_{kind}s.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("Saved", out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.3, 0.75, 1.0])
    p.add_argument("--data-root", default="./data")
    p.add_argument("--checkpoint-dir", default="./checkpoints")
    p.add_argument("--results-dir", default="./results")
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for kind in ("vehicle", "animal"):
        make_grid(kind, args.alphas, args, device)


if __name__ == "__main__":
    main()
