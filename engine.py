"""Training / evaluation loops shared by Task 1 and Task 2.

Two training modes:
  'joint'    : loss = alpha * L_rec + (1 - alpha) * L_cls      (paper eq. 17)
               trains encoders + both decoders.
  'decoders' : encoders frozen; loss = L_rec + L_cls.
               The two decoders have separate parameters, so this trains each
               decoder on its OWN full objective - independent of alpha, as
               shown in eq. (7) of the paper. Alpha only enters through which
               encoder is used.

Overfitting control: validation split, early stopping with best-checkpoint
restore, AdamW weight decay, cosine learning-rate decay, train-time
augmentation (see data.py) and dropout in the classifier."""
import copy
import math
import time

import torch

from data import augment_batch, to_float
from losses import classification_loss, reconstruction_loss, ssim_per_image


def _generator(device, seed):
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    return g


def run_epoch(model, loader, device, cfg, alpha, mode, optimizer=None, augment=False):
    training = optimizer is not None
    model.train(training)
    # Validation / test always use the same fixed AWGN realisation -> comparable epochs.
    gen = None if training else _generator(device, cfg.eval_noise_seed)
    sums = dict(loss=0.0, rec=0.0, cls=0.0, correct=0, n=0)
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            x = to_float(images, device)
            labels = labels.to(device, non_blocking=True)
            if augment:
                x = augment_batch(x)
            rec_img, logits = model(x, generator=gen)
            l_rec = reconstruction_loss(rec_img, x, cfg.beta)
            l_cls = classification_loss(logits, labels)
            if mode == "joint":
                loss = alpha * l_rec + (1.0 - alpha) * l_cls
            else:
                loss = l_rec + l_cls
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            n = x.size(0)
            sums["n"] += n
            sums["loss"] += loss.item() * n
            sums["rec"] += l_rec.item() * n
            sums["cls"] += l_cls.item() * n
            sums["correct"] += (logits.argmax(1) == labels).sum().item()
    n = max(sums["n"], 1)
    return dict(loss=sums["loss"] / n, rec_loss=sums["rec"] / n,
                cls_loss=sums["cls"] / n, accuracy=100.0 * sums["correct"] / n)


@torch.no_grad()
def evaluate_full(model, loader, device, cfg):
    """Final metrics: accuracy, CE, and per-image MSE / PSNR / SSIM (averaged)."""
    model.eval()
    gen = _generator(device, cfg.eval_noise_seed)
    s = dict(correct=0, ce=0.0, mse=0.0, psnr=0.0, ssim=0.0, n=0)
    for images, labels in loader:
        x = to_float(images, device)
        labels = labels.to(device)
        rec_img, logits = model(x, generator=gen)
        mse_i = (rec_img - x).pow(2).flatten(1).mean(1)
        s["mse"] += mse_i.sum().item()
        s["psnr"] += (10.0 * torch.log10(1.0 / mse_i.clamp_min(1e-12))).sum().item()
        s["ssim"] += ssim_per_image(rec_img, x).sum().item()
        s["ce"] += classification_loss(logits, labels).item() * x.size(0)
        s["correct"] += (logits.argmax(1) == labels).sum().item()
        s["n"] += x.size(0)
    n = s["n"]
    return dict(accuracy=100.0 * s["correct"] / n, ce=s["ce"] / n,
                mse=s["mse"] / n, psnr=s["psnr"] / n, ssim=s["ssim"] / n)


def train_phase(model, loaders, device, cfg, alpha, mode, epochs, phase, task, log):
    """Trains one phase with early stopping on the validation set.

    joint    -> monitors the alpha-weighted validation loss; restores the best model.
    decoders -> monitors validation L_rec and L_cls separately and keeps the
                best reconstruction decoder and the best classifier independently.
    Returns the list of per-epoch history rows."""
    if epochs <= 0:
        return []
    params = [p for p in (model.parameters() if mode == "joint" else model.decoder_parameters())
              if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs,
                                                           eta_min=cfg.learning_rate * 0.01)

    best = {"joint": math.inf, "rec": math.inf, "cls": math.inf}
    best_state = {}
    since_improve = 0
    history = []
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        tr = run_epoch(model, loaders["train"], device, cfg, alpha, mode, optimizer,
                       augment=cfg.augment)
        va = run_epoch(model, loaders["val"], device, cfg, alpha, mode)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        improved = False
        if mode == "joint":
            if va["loss"] < best["joint"] - 1e-6:
                best["joint"] = va["loss"]
                best_state["model"] = copy.deepcopy(model.state_dict())
                improved = True
        else:
            if va["rec_loss"] < best["rec"] - 1e-6:
                best["rec"] = va["rec_loss"]
                best_state["rec"] = copy.deepcopy(model.reconstruction_decoder.state_dict())
                improved = True
            if va["cls_loss"] < best["cls"] - 1e-6:
                best["cls"] = va["cls_loss"]
                best_state["cls"] = copy.deepcopy(model.classification_decoder.state_dict())
                improved = True
        since_improve = 0 if improved else since_improve + 1

        row = {"task": task, "alpha": alpha, "phase": phase, "epoch": epoch, "lr": lr}
        row.update({f"train_{k}": v for k, v in tr.items()})
        row.update({f"val_{k}": v for k, v in va.items()})
        row["gap_accuracy"] = tr["accuracy"] - va["accuracy"]
        row["seconds"] = time.perf_counter() - t0
        history.append(row)
        log(f"[{task} a={alpha:.2f} {phase}] ep {epoch:3d}/{epochs} "
            f"train acc {tr['accuracy']:6.2f}% rec {tr['rec_loss']:.4f} | "
            f"val acc {va['accuracy']:6.2f}% rec {va['rec_loss']:.4f} cls {va['cls_loss']:.4f} "
            f"| {'*' if improved else ' '} {row['seconds']:.1f}s")
        if since_improve >= cfg.patience:
            log(f"Early stopping after {epoch} epochs (no val improvement for {cfg.patience}).")
            break

    # restore best weights
    if mode == "joint":
        model.load_state_dict(best_state["model"])
    else:
        model.reconstruction_decoder.load_state_dict(best_state["rec"])
        model.classification_decoder.load_state_dict(best_state["cls"])
    return history
