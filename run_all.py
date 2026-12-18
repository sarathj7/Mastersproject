"""Run the whole experiment (or parts of it).

Examples
  python run_all.py                                  # all 12 alphas, Task 1 + Task 2 + comparison + plots
  python run_all.py --alphas 0.75 0.9                # only these alphas
  python run_all.py --steps task2 compare plots      # e.g. redo Task 2 only
  python run_all.py --smoke                          # 2-minute end-to-end test
  python run_all.py --data-root /scratch/me/cifar    # where cifar-10-batches-py/ lives
"""
import argparse
import os
import sys
import time

import torch

from config import CFG, alpha_tag
from experiment import compare_decoders, run_task1, run_task2


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--alphas", type=float, nargs="+", default=list(CFG.alpha_values))
    p.add_argument("--steps", nargs="+", default=["task1", "task2", "compare", "plots"],
                   choices=["task1", "task2", "compare", "plots"])
    p.add_argument("--smoke", action="store_true", help="tiny data + 2 epochs, to test the pipeline")
    for name in ("data_root", "checkpoint_dir", "results_dir"):
        p.add_argument("--" + name.replace("_", "-"), default=getattr(CFG, name))
    for name in ("epochs_task1_joint", "epochs_task1_decoders", "epochs_task2", "patience",
                 "batch_size", "num_workers", "encoder_res_blocks", "animal_train_samples"):
        p.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(CFG, name))
    for name in ("beta", "snr_db", "learning_rate", "weight_decay", "classifier_dropout", "val_fraction"):
        p.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(CFG, name))
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--limit", type=int, default=None,
                   help="use only N images per split (quick tests, not for results)")
    args = p.parse_args()

    cfg = CFG
    for k, v in vars(args).items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    cfg.augment = not args.no_augment
    limit = args.limit
    if args.smoke:
        limit = 256
        cfg.epochs_task1_joint = cfg.epochs_task1_decoders = cfg.epochs_task2 = 2
        cfg.results_dir = os.path.join(cfg.results_dir, "smoke")
        cfg.checkpoint_dir = os.path.join(cfg.checkpoint_dir, "smoke")

    os.makedirs(cfg.results_dir, exist_ok=True)
    log_path = os.path.join(cfg.results_dir, "train_log.txt")

    def log(msg):
        line = time.strftime("%H:%M:%S ") + msg
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    tags = [alpha_tag(a) for a in args.alphas]
    if len(set(tags)) != len(tags):
        sys.exit(f"Duplicate alpha tags {tags}")
    log(f"Device {device} | alphas {tags} | steps {args.steps} | config {vars(cfg)}")

    for alpha in args.alphas:
        if "task1" in args.steps:
            run_task1(cfg, alpha, device, log, limit)
        if "task2" in args.steps:
            run_task2(cfg, alpha, device, log, limit)
        if "compare" in args.steps:
            compare_decoders(cfg, alpha, device, log, limit)
    if "plots" in args.steps:
        from plot_summary import make_all_plots
        make_all_plots(cfg.results_dir)
    log("Finished.")


if __name__ == "__main__":
    main()
