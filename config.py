"""Central configuration. Every value can be overridden from the command line
(see run_all.py --help), so you normally do not need to edit this file."""
from dataclasses import dataclass, field


@dataclass
class Config:
    # ---- paths -------------------------------------------------------------
    data_root: str = "./data"            # folder that contains cifar-10-batches-py/
    checkpoint_dir: str = "./checkpoints"
    results_dir: str = "./results"

    # ---- experiment --------------------------------------------------------
    alpha_values: tuple = (0.0, 0.3, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85,
                           0.9, 0.95, 0.99, 1.0)
    beta: float = 0.25                   # (1-beta)*MSE + beta*(1-SSIM)
    snr_db: float = 3.0                  # AWGN SNR per channel use
    channel_uses_per_view: int = 50      # 4 views x 50 = 200 channel uses
    encoder_width: int = 32
    encoder_res_blocks: int = 6          # paper (ResNet14): 6 residual blocks

    # ---- data --------------------------------------------------------------
    val_fraction: float = 0.1            # stratified validation split of the TRAIN set
    animal_train_samples: int = None     # None = all 30,000 animal images
    augment: bool = True                 # random flip + random shift (train only)

    # ---- optimisation ------------------------------------------------------
    batch_size: int = 64
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4           # AdamW (decoupled) weight decay
    classifier_dropout: float = 0.3

    # Task 1, phase A: joint training of encoders + both decoders with alpha
    epochs_task1_joint: int = 150
    # Task 1, phase B: encoders frozen, both decoders trained on their own loss
    epochs_task1_decoders: int = 100
    # Task 2: transferred frozen encoders, new animal decoders
    epochs_task2: int = 150
    patience: int = 20                   # early stopping on the validation set

    # ---- misc --------------------------------------------------------------
    num_workers: int = 0                 # data is in memory; >0 only adds processes
    seed: int = 42
    eval_noise_seed: int = 1234          # fixed AWGN realisation for val/test


CFG = Config()


def alpha_tag(alpha):
    """Unique, readable tag: 0.65 -> '0.65', 1 -> '1.00' (no rounding clashes)."""
    return f"{float(alpha):.2f}"
