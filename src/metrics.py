# Метрики качества 
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def psnr(ref, test):
    return float(peak_signal_noise_ratio(ref, np.clip(test, 0, 1), data_range=1.0))


def ssim(ref, test):
    return float(structural_similarity(ref, np.clip(test, 0, 1),
                                       channel_axis=2, data_range=1.0))


def ssim_on_mask(ref, test, mask):
    _, smap = structural_similarity(ref, np.clip(test, 0, 1), channel_axis=2,
                                    data_range=1.0, full=True)
    smap = smap.mean(axis=2)
    return float(smap[mask > 0].mean())


def psnr_on_mask(ref, test, mask):
    m = mask > 0
    mse = np.mean((ref[m] - np.clip(test, 0, 1)[m]) ** 2)
    return float(10 * np.log10(1.0 / max(mse, 1e-12)))


def iou(a, b):
    a, b = a > 0, b > 0
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


def dice(a, b):
    a, b = a > 0, b > 0
    s = a.sum() + b.sum()
    return float(2 * np.logical_and(a, b).sum() / s) if s else 1.0
