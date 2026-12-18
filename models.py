"""Multi-view semantic communication model (4 sensing nodes, AWGN channel)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, transpose=False):
        super().__init__()
        if transpose:
            self.conv1 = nn.ConvTranspose2d(in_ch, out_ch, 4, stride=stride, padding=1, bias=False)
            self.conv2 = nn.ConvTranspose2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        else:
            self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
            self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn1, self.bn2 = nn.BatchNorm2d(out_ch), nn.BatchNorm2d(out_ch)
        if stride != 1 or in_ch != out_ch:
            conv = (nn.ConvTranspose2d(in_ch, out_ch, 1, stride=stride,
                                       output_padding=stride - 1, bias=False)
                    if transpose and stride > 1 else
                    nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False))
            self.skip = nn.Sequential(conv, nn.BatchNorm2d(out_ch))
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.skip(x))


class ViewEncoder(nn.Module):
    """One sensing node: 16x16x3 quarter -> `channel_uses` real symbols with
    average power 1 per channel use (per image, per node; paper eq. (1))."""

    def __init__(self, channel_uses=50, width=32, res_blocks=6):
        super().__init__()
        self.initial = nn.Sequential(
            nn.Conv2d(3, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width), nn.ReLU())
        self.res_blocks = nn.Sequential(*[ResidualBlock(width, width) for _ in range(res_blocks)])
        self.fc = nn.Linear(width * 16 * 16, channel_uses)

    def forward(self, x):
        x = self.fc(torch.flatten(self.res_blocks(self.initial(x)), 1))
        power = x.pow(2).mean(dim=1, keepdim=True).clamp_min(1e-8)
        return x / power.sqrt()


class ReconstructionDecoder(nn.Module):
    def __init__(self, total_channel_uses=200, width=32):
        super().__init__()
        self.width = width
        self.fc1 = nn.Linear(total_channel_uses, 512)
        self.fc2 = nn.Linear(512, width * 8 * 8)
        self.block1 = ResidualBlock(width, width)
        self.up1 = ResidualBlock(width, width // 2, stride=2, transpose=True)
        self.up2 = ResidualBlock(width // 2, width // 4, stride=2, transpose=True)
        self.block2 = ResidualBlock(width // 4, width // 4)
        self.final = nn.ConvTranspose2d(width // 4, 3, kernel_size=3, stride=1, padding=1)

    def forward(self, y):
        x = F.relu(self.fc2(F.relu(self.fc1(y))))
        x = x.view(y.size(0), self.width, 8, 8)
        x = self.block2(self.up2(self.up1(self.block1(x))))
        return torch.sigmoid(self.final(x))          # 32x32, pixels in [0, 1]


class ClassificationDecoder(nn.Module):
    """Three fully connected layers (paper), with dropout against overfitting."""

    def __init__(self, total_channel_uses=200, num_classes=4, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(total_channel_uses, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, num_classes))

    def forward(self, y):
        return self.net(y)


class SemanticCommModel(nn.Module):
    """Used for both tasks: Task 1 (4 vehicle classes) and Task 2 (6 animal
    classes, encoders copied from Task 1 and frozen)."""

    def __init__(self, cfg, num_classes):
        super().__init__()
        self.snr_db = cfg.snr_db
        self.encoders = nn.ModuleList([
            ViewEncoder(cfg.channel_uses_per_view, cfg.encoder_width, cfg.encoder_res_blocks)
            for _ in range(4)])
        total = 4 * cfg.channel_uses_per_view
        self.reconstruction_decoder = ReconstructionDecoder(total, cfg.encoder_width)
        self.classification_decoder = ClassificationDecoder(total, num_classes,
                                                            cfg.classifier_dropout)
        self.encoders_frozen = False

    @staticmethod
    def split_views(x):
        return [x[:, :, :16, :16], x[:, :, :16, 16:], x[:, :, 16:, :16], x[:, :, 16:, 16:]]

    def encode(self, x):
        return torch.cat([enc(v) for enc, v in zip(self.encoders, self.split_views(x))], dim=1)

    def channel(self, c, generator=None):
        noise_std = (10.0 ** (-self.snr_db / 10.0)) ** 0.5   # signal power = 1
        noise = torch.randn(c.shape, device=c.device, dtype=c.dtype, generator=generator)
        return c + noise_std * noise

    def forward(self, x, generator=None):
        y = self.channel(self.encode(x), generator)
        return self.reconstruction_decoder(y), self.classification_decoder(y)

    # ---- freezing ----------------------------------------------------------
    def freeze_encoders(self):
        for p in self.encoders.parameters():
            p.requires_grad = False
        self.encoders_frozen = True
        self.encoders.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.encoders_frozen:
            self.encoders.eval()      # keep BatchNorm running statistics fixed
        return self

    def decoder_parameters(self):
        return (list(self.reconstruction_decoder.parameters())
                + list(self.classification_decoder.parameters()))
