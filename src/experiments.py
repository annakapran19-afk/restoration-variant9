import cv2
import numpy as np

from . import spatial, wavelet
from .metrics import psnr, ssim, ssim_on_mask
from .utils import rgb2gray


def edge_mask(img, dilate=2):
     # Выделение границ и морфологическое расширение контуров
    gray = (rgb2gray(img) * 255).astype(np.uint8)
    edges = cv2.Canny(gray, 60, 150)

    kernel = np.ones(
        (2 * dilate + 1, 2 * dilate + 1),
        np.uint8
    )
    return cv2.dilate(edges, kernel)


def denoise_comparison(img, sigma=0.05, seed=1):
    rng = np.random.default_rng(seed)

    # Генерация зашумленной копии изображения I_noisy = clip(I + N(0, sigma^2), 0, 1)
    noisy = np.clip(
        img + rng.normal(0, sigma, img.shape).astype(np.float32),
        0,
        1
    )

    families = {
        "Гаусс": [
            lambda x, s=s: spatial.gaussian_filter(x, s)
            for s in (0.8, 1.2, 1.6)
        ],
        "Медиана": [
            lambda x, k=k: spatial.median_filter(x, k)
            for k in (3, 5)
        ],
        "Билатеральный": [
            lambda x, a=a: spatial.bilateral_filter(x, 9, a, 4.0)
            for a in (0.08, 0.12, 0.18)
        ],
        "Перона–Малик": [
            lambda x, k=k, n=n: spatial.perona_malik(
                x, n, k, 0.2
            )
            for k, n in ((0.05, 10), (0.08, 15), (0.12, 20))
        ],
        "Вейвлет BayesShrink": [
            lambda x, s=s: wavelet.wavelet_denoise_rgb(x, scale=s)
            for s in (0.8, 1.0, 1.3)
        ],
    }

    mask = edge_mask(img)
    rows = []
    outputs = {"Исходный с шумом": noisy}

    rows.append({
        "method": "Зашумлённое",
        "psnr": psnr(img, noisy),
        "ssim": ssim(img, noisy),
        "edge_ssim": ssim_on_mask(img, noisy, mask),
    })

    for name, candidates in families.items():
        best = None
        best_psnr = -1

        for method in candidates:
            result = method(noisy)
            value = psnr(img, result)

            if value > best_psnr:
                best = result
                best_psnr = value

        outputs[name] = best

        rows.append({
            "method": name,
            "psnr": best_psnr,
            "ssim": ssim(img, best),
            "edge_ssim": ssim_on_mask(img, best, mask),
        })

    return rows, outputs, noisy
