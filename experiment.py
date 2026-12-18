"""Task 1, Task 2 and the decoder comparison for one alpha value."""
import csv
import os

import torch

from config import alpha_tag
from data import make_loaders
from engine import evaluate_full, train_phase
from models import SemanticCommModel


# --------------------------------------------------------------------------- io
def write_rows(path, rows):
    if not rows:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def upsert_rows(path, rows, key_fields):
    """Replace rows with the same key (e.g. task+alpha+split), keep the rest."""
    existing = []
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as f:
            existing = list(csv.DictReader(f))
    keys = {tuple(str(r[k]) for k in key_fields) for r in rows}
    existing = [r for r in existing if tuple(str(r[k]) for k in key_fields) not in keys]
    fields = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(existing + rows)


def _ckpt(cfg, task, alpha):
    name = "task1_vehicle" if task == "task1" else "task2_animal"
    return os.path.join(cfg.checkpoint_dir, f"{name}_alpha_{alpha_tag(alpha)}.pt")


def _final_metrics(model, loaders, device, cfg, task, alpha, epochs_used):
    rows = []
    for split in ("train_eval", "val", "test"):
        m = evaluate_full(model, loaders[split], device, cfg)
        rows.append({"task": task, "alpha": alpha_tag(alpha),
                     "split": "train" if split == "train_eval" else split,
                     **m, **epochs_used})
    return rows


# ----------------------------------------------------------------------- task 1
def run_task1(cfg, alpha, device, log, limit=None):
    loaders, sizes = make_loaders(cfg, "vehicle", limit)
    log(f"Task 1 (vehicles) alpha={alpha} | sizes {sizes}")
    torch.manual_seed(cfg.seed)
    model = SemanticCommModel(cfg, num_classes=4).to(device)

    # Phase A: joint training with alpha (encoders learn what to transmit)
    hist = train_phase(model, loaders, device, cfg, alpha, "joint",
                       cfg.epochs_task1_joint, "A_joint", "task1", log)
    # Phase B: freeze encoders, train each decoder fully (paper, Sec. IV)
    model.freeze_encoders()
    hist += train_phase(model, loaders, device, cfg, alpha, "decoders",
                        cfg.epochs_task1_decoders, "B_decoders", "task1", log)

    epochs_used = {"epochs_A": sum(r["phase"] == "A_joint" for r in hist),
                   "epochs_B": sum(r["phase"] == "B_decoders" for r in hist)}
    summary = _final_metrics(model, loaders, device, cfg, "task1", alpha, epochs_used)
    write_rows(os.path.join(cfg.results_dir, f"history_task1_alpha_{alpha_tag(alpha)}.csv"), hist)
    upsert_rows(os.path.join(cfg.results_dir, "summary.csv"), summary, ["task", "alpha", "split"])
    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "alpha": alpha,
                "config": vars(cfg), "num_classes": 4, "summary": summary},
               _ckpt(cfg, "task1", alpha))
    test = [r for r in summary if r["split"] == "test"][0]
    log(f"Task 1 alpha={alpha} TEST: acc {test['accuracy']:.2f}% PSNR {test['psnr']:.2f} dB "
        f"SSIM {test['ssim']:.3f}")
    return summary


# ----------------------------------------------------------------------- task 2
def run_task2(cfg, alpha, device, log, limit=None):
    path1 = _ckpt(cfg, "task1", alpha)
    if not os.path.exists(path1):
        raise FileNotFoundError(f"{path1} missing - run Task 1 for alpha={alpha} first.")
    loaders, sizes = make_loaders(cfg, "animal", limit)
    log(f"Task 2 (animals) alpha={alpha} | encoder from {path1} | sizes {sizes}")
    torch.manual_seed(cfg.seed + 1000)
    model = SemanticCommModel(cfg, num_classes=6).to(device)
    state1 = torch.load(path1, map_location=device)["model_state_dict"]
    model.encoders.load_state_dict(
        {k[len("encoders."):]: v for k, v in state1.items() if k.startswith("encoders.")},
        strict=True)
    model.freeze_encoders()

    hist = train_phase(model, loaders, device, cfg, alpha, "decoders",
                       cfg.epochs_task2, "decoders", "task2", log)
    epochs_used = {"epochs_A": 0, "epochs_B": len(hist)}
    summary = _final_metrics(model, loaders, device, cfg, "task2", alpha, epochs_used)

    # sanity check: the encoder really stayed frozen
    for k, v in model.encoders.state_dict().items():
        if not torch.equal(v, state1["encoders." + k]):
            raise RuntimeError(f"Encoder tensor {k} changed during Task 2 - it is not frozen.")

    write_rows(os.path.join(cfg.results_dir, f"history_task2_alpha_{alpha_tag(alpha)}.csv"), hist)
    upsert_rows(os.path.join(cfg.results_dir, "summary.csv"), summary, ["task", "alpha", "split"])
    torch.save({"model_state_dict": model.state_dict(), "alpha": alpha,
                "config": vars(cfg), "num_classes": 6, "encoder_source": path1,
                "summary": summary}, _ckpt(cfg, "task2", alpha))
    test = [r for r in summary if r["split"] == "test"][0]
    log(f"Task 2 alpha={alpha} TEST: acc {test['accuracy']:.2f}% PSNR {test['psnr']:.2f} dB "
        f"SSIM {test['ssim']:.3f}")
    return summary


# ------------------------------------------------------------ decoder comparison
@torch.no_grad()
def compare_decoders(cfg, alpha, device, log, limit=None):
    """Vehicle-trained decoder 1 vs animal-trained decoder 2 on both test sets,
    same encoder output and same noise realisation for both decoders."""
    from data import to_float
    from losses import ssim_per_image

    m1 = SemanticCommModel(cfg, 4).to(device)
    m1.load_state_dict(torch.load(_ckpt(cfg, "task1", alpha), map_location=device)["model_state_dict"])
    m2 = SemanticCommModel(cfg, 6).to(device)
    m2.load_state_dict(torch.load(_ckpt(cfg, "task2", alpha), map_location=device)["model_state_dict"])
    m1.eval(); m2.eval()
    rows = []
    for kind in ("vehicle", "animal"):
        loaders, _ = make_loaders(cfg, kind, limit)
        g = torch.Generator(device=device); g.manual_seed(cfg.eval_noise_seed)
        s = {f"decoder{d}_{m}": 0.0 for d in (1, 2) for m in ("mse", "psnr", "ssim")}
        n = 0
        for images, _ in loaders["test"]:
            x = to_float(images, device)
            y = m2.channel(m2.encode(x), g)
            for d, dec in ((1, m1.reconstruction_decoder), (2, m2.reconstruction_decoder)):
                r = dec(y)
                mse_i = (r - x).pow(2).flatten(1).mean(1)
                s[f"decoder{d}_mse"] += mse_i.sum().item()
                s[f"decoder{d}_psnr"] += (10 * torch.log10(1 / mse_i.clamp_min(1e-12))).sum().item()
                s[f"decoder{d}_ssim"] += ssim_per_image(r, x).sum().item()
            n += x.size(0)
        rows.append({"alpha": alpha_tag(alpha), "dataset": kind, "images": n,
                     **{k: v / n for k, v in s.items()}})
    upsert_rows(os.path.join(cfg.results_dir, "decoder_comparison.csv"), rows, ["alpha", "dataset"])
    log(f"Decoder comparison alpha={alpha}: " + "; ".join(
        f"{r['dataset']}: D1 {r['decoder1_psnr']:.2f} dB / D2 {r['decoder2_psnr']:.2f} dB" for r in rows))
    return rows
