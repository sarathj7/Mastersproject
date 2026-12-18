"""Loss functions following Tillmann et al., eq. (17).

SSIM uses the standard definition also used by TensorFlow's tf.image.ssim
(which the paper uses): 11x11 Gaussian window, sigma = 1.5, K1 = 0.01,
K2 = 0.03, data range 1, 'valid' filtering (no zero padding)."""
import torch
import torch.nn.functional as F

_WINDOW_CACHE = {}


def _gaussian_window(size=11, sigma=1.5, channels=3, device=None, dtype=None):
    key = (size, sigma, channels, device, dtype)
    if key not in _WINDOW_CACHE:
        coords = torch.arange(size, dtype=torch.float64) - (size - 1) / 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g = g / g.sum()
        w2d = torch.outer(g, g)
        w = w2d.expand(channels, 1, size, size).contiguous()
        _WINDOW_CACHE[key] = w.to(device=device, dtype=dtype)
    return _WINDOW_CACHE[key]


def ssim_per_image(x, y, data_range=1.0, size=11, sigma=1.5, k1=0.01, k2=0.03):
    """Returns SSIM for every image in the batch, shape (N,)."""
    c = x.size(1)
    w = _gaussian_window(size, sigma, c, x.device, x.dtype)
    c1, c2 = (k1 * data_range) ** 2, (k2 * data_range) ** 2
    filt = lambda t: F.conv2d(t, w, groups=c)              # valid filtering
    mu_x, mu_y = filt(x), filt(y)
    sigma_x = filt(x * x) - mu_x ** 2
    sigma_y = filt(y * y) - mu_y ** 2
    sigma_xy = filt(x * y) - mu_x * mu_y
    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x ** 2 + mu_y ** 2 + c1) * (sigma_x + sigma_y + c2))
    return ssim_map.flatten(1).mean(1)


def reconstruction_loss(reconstruction, target, beta):
    mse = F.mse_loss(reconstruction, target)
    if beta == 0:
        return mse
    return (1.0 - beta) * mse + beta * (1.0 - ssim_per_image(reconstruction, target).mean())


def classification_loss(logits, labels):
    return F.cross_entropy(logits, labels)
