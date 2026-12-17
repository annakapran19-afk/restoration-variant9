import numpy as np
import cv2
from . import spatial, frequency, wavelet
from .utils import rgb2lab, lab2rgb


def restore_colors(img, strength=0.04):
    lab = rgb2lab(np.clip(img, 0, 1))
    factor = 1.0 + float(np.clip(strength, 0.0, 0.10))
    if factor == 1.0:
        return np.clip(img, 0, 1).astype(np.float32).copy()
    lab[..., 1] *= factor
    lab[..., 2] *= factor
    return lab2rgb(lab)


def restore(image, cfg=None):
    config = dict(
        wavelet="sym4",
        level=4,
        wav_scale=1.0,
        bil_d=7,
        bil_sigma_color=8.0,
        bil_sigma_space=3.0,
        bil_strength=0.30,
        color_strength=0.04,
        homo_gl=0.80,
        homo_gh=1.20,
        homo_d0=0.04,
        homo_strength=0.50,
        clahe_clip=1.5,
        clahe_blend=0.20,
        # gains идут от мелкого масштаба к крупному: (L1, L2, L3)
        boost=(0.94, 1.04, 1.07),
    )
    if cfg:
        config.update(cfg)

    original = np.clip(image, 0, 1).astype(np.float32)
    stages = {"original": original.copy()}
    aux = {}

    x = wavelet.wavelet_denoise_rgb(
        original, config["wavelet"], config["level"], config["wav_scale"]
    )
    stages["1_wavelet"] = x

    # Оценка до/после диагностический показатель шума
    luma_original = cv2.cvtColor(original, cv2.COLOR_RGB2YCrCb)[..., 0]
    luma_wavelet = cv2.cvtColor(x, cv2.COLOR_RGB2YCrCb)[..., 0]
    aux["wavelet_noise_sigma_before"] = wavelet.estimate_noise_sigma(
        luma_original, config["wavelet"]
    )
    aux["wavelet_noise_sigma_after"] = wavelet.estimate_noise_sigma(
        luma_wavelet, config["wavelet"]
    )

    x = spatial.bilateral_lab(
        x,
        d=config["bil_d"],
        sigma_color=config["bil_sigma_color"],
        sigma_space=config["bil_sigma_space"],
        strength=config["bil_strength"],
    )
    stages["2_bilateral"] = x

    x = restore_colors(x, config["color_strength"])
    stages["3_color"] = x

    x, homomorphic_transfer = frequency.homomorphic_rgb(
        x,
        strength=config["homo_strength"],
        gamma_l=config["homo_gl"],
        gamma_h=config["homo_gh"],
        d0_frac=config["homo_d0"],
    )
    stages["4_homomorphic"] = x
    aux["homo_H"] = homomorphic_transfer

    x = spatial.clahe_lab(
        x, clip_limit=config["clahe_clip"], blend=config["clahe_blend"]
    )
    stages["5_clahe"] = x

    x = wavelet.wavelet_detail_boost(x, config["boost"], config["wavelet"])
    stages["6_detail"] = x
    return stages, aux
