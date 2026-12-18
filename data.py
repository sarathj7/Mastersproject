"""CIFAR-10 vehicle / animal subsets with a stratified train/validation split.

Images are kept as one uint8 tensor in memory (fast on GPU servers) and
converted to float in [0, 1] per batch. Augmentation is applied to training
batches only, on the device, by `augment_batch`."""
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

# CIFAR-10 labels: airplane=0, automobile=1, bird=2, cat=3, deer=4,
# dog=5, frog=6, horse=7, ship=8, truck=9
VEHICLE_LABELS = (0, 1, 8, 9)
ANIMAL_LABELS = (2, 3, 4, 5, 6, 7)
TASK_LABELS = {"vehicle": VEHICLE_LABELS, "animal": ANIMAL_LABELS}


def _load_cifar(root, train):
    try:
        ds = datasets.CIFAR10(root=root, train=train, download=False)
    except RuntimeError:
        ds = datasets.CIFAR10(root=root, train=train, download=True)
    images = torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous()  # N,3,32,32 uint8
    labels = torch.tensor(ds.targets, dtype=torch.long)
    return images, labels


def _subset(images, labels, kind):
    allowed = TASK_LABELS[kind]
    mask = torch.zeros_like(labels, dtype=torch.bool)
    remap = torch.full((10,), -1, dtype=torch.long)
    for new, old in enumerate(allowed):
        mask |= labels == old
        remap[old] = new
    return images[mask], remap[labels[mask]]


def _stratified_split(labels, val_fraction, seed):
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for c in labels.unique().tolist():
        idx = np.flatnonzero(labels.numpy() == c)
        rng.shuffle(idx)
        n_val = int(round(len(idx) * val_fraction))
        val_idx.extend(idx[:n_val])
        train_idx.extend(idx[n_val:])
    return torch.tensor(sorted(train_idx)), torch.tensor(sorted(val_idx))


def _stratified_subsample(labels, n, seed):
    """Keep n samples with the same class balance (used for animal_train_samples)."""
    rng = np.random.default_rng(seed + 7)
    classes = labels.unique().tolist()
    per_class = n // len(classes)
    keep = []
    for c in classes:
        idx = np.flatnonzero(labels.numpy() == c)
        rng.shuffle(idx)
        keep.extend(idx[:per_class])
    return torch.tensor(sorted(keep))


def make_loaders(cfg, kind, limit=None):
    """Returns dict with 'train', 'train_eval', 'val', 'test' loaders.

    'train_eval' is the training set without shuffling/augmentation; it is
    used only to measure the train/test generalisation gap.
    `limit` (int) shrinks every split - for quick smoke tests only."""
    tr_img, tr_lab = _subset(*_load_cifar(cfg.data_root, True), kind)
    te_img, te_lab = _subset(*_load_cifar(cfg.data_root, False), kind)

    if kind == "animal" and cfg.animal_train_samples:
        keep = _stratified_subsample(tr_lab, cfg.animal_train_samples, cfg.seed)
        tr_img, tr_lab = tr_img[keep], tr_lab[keep]

    train_idx, val_idx = _stratified_split(tr_lab, cfg.val_fraction, cfg.seed)
    splits = {
        "train": (tr_img[train_idx], tr_lab[train_idx]),
        "val": (tr_img[val_idx], tr_lab[val_idx]),
        "test": (te_img, te_lab),
    }
    if limit:
        splits = {k: (x[:limit], y[:limit]) for k, (x, y) in splits.items()}

    # The images are already one tensor in memory, so worker processes are not needed.
    # Workers are never kept alive between calls (persistent_workers=False): kept-alive
    # workers from every alpha/task piled up and hit "Too many open files" on the server.
    pin = torch.cuda.is_available()
    common = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers,
                  pin_memory=pin, persistent_workers=False)
    loaders = {
        "train": DataLoader(TensorDataset(*splits["train"]), shuffle=True,
                            drop_last=True, **common),
        "train_eval": DataLoader(TensorDataset(*splits["train"]), shuffle=False, **common),
        "val": DataLoader(TensorDataset(*splits["val"]), shuffle=False, **common),
        "test": DataLoader(TensorDataset(*splits["test"]), shuffle=False, **common),
    }
    sizes = {k: len(v[1]) for k, v in splits.items()}
    return loaders, sizes


def to_float(images_uint8, device):
    return images_uint8.to(device, non_blocking=True).float().div_(255.0)


def augment_batch(x, max_shift=2):
    """Random horizontal flip + random shift of up to `max_shift` pixels
    (reflect padding). The reconstruction target is the augmented image itself,
    so the task stays consistent. Small shifts keep the four 16x16 views
    meaningful while still breaking pixel-exact memorisation."""
    n = x.size(0)
    flip = torch.rand(n, device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    if max_shift > 0:
        padded = F.pad(x, [max_shift] * 4, mode="reflect")
        dx = torch.randint(0, 2 * max_shift + 1, (n,), device=x.device)
        dy = torch.randint(0, 2 * max_shift + 1, (n,), device=x.device)
        # Gather per-sample crops with index arithmetic (no Python loop).
        ar = torch.arange(32, device=x.device)
        rows = (dy[:, None] + ar[None, :])                      # n,32
        cols = (dx[:, None] + ar[None, :])                      # n,32
        idx_r = rows[:, None, :, None].expand(n, 3, 32, padded.size(3))
        x = padded.gather(2, idx_r)
        idx_c = cols[:, None, None, :].expand(n, 3, 32, 32)
        x = x.gather(3, idx_c)
    return x
