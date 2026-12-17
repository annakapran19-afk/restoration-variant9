# Подготовка графических материалов для 3D 
import cv2
import numpy as np
from . import frequency
from .utils import rgb2lab


def height_map(img, hp_frac=0.012):
 # Относительная карта высот через гауссов ВЧ-фильтр ДПФ, выделяет микрорельеф мазков и кракелюра
    L = rgb2lab(img)[..., 0] / 100
    H = frequency.highpass(L.shape, hp_frac * max(L.shape), kind="gaussian")
    hp = frequency.apply_filter(L, H)
    lo, hi = np.percentile(hp, [1, 99])
    return np.clip((hp - lo) / (hi - lo + 1e-9), 0, 1).astype(np.float32)


def normal_map(height, strength=3.0):
# Карта нормалей по градиентам Собеля: n = normalize(-s*gx, +s*gy, 1)
    gx = cv2.Sobel(height, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(height, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    n = np.stack([-strength * gx, strength * gy, np.ones_like(gx)], axis=2)
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return (n * 0.5 + 0.5).astype(np.float32)


def roughness_map(crack_binary, base=0.45, crack_gain=0.35, blur=1.2):
  # Карта шероховатости, глянец лака (0.45) + матовость в трещинах кракелюра (+0.35)
    m = cv2.GaussianBlur((crack_binary > 0).astype(np.float32), (0, 0), blur)
    return np.clip(base + crack_gain * m, 0, 1).astype(np.float32)


def regions_to_svg(labels, path, min_area_frac=0.004, epsilon=2.5, colors=None):
    # Векторизация контуров областей сегментации в SVG.
    h, w = labels.shape
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
           f'viewBox="0 0 {w} {h}" fill="none" stroke-width="1.5">']
    n_paths = n_pts = 0
    palette = colors or ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
                         "#008080", "#9a6324", "#800000", "#808000", "#000075"]
    for lab in np.unique(labels):
        if lab == 0:
            continue
        mask = (labels == lab).astype(np.uint8)
        if mask.sum() < min_area_frac * labels.size:
            continue
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in cnts:
            if cv2.contourArea(c) < 0.5 * min_area_frac * labels.size:
                continue
            ap = cv2.approxPolyDP(c, epsilon, True).reshape(-1, 2)
            if len(ap) < 3:
                continue
            d = "M " + " L ".join(f"{x},{y}" for x, y in ap) + " Z"
            out.append(f'<path id="region_{int(lab)}" d="{d}" stroke="{palette[int(lab) % len(palette)]}"/>')
            n_paths += 1; n_pts += len(ap)
    out.append("</svg>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    return n_paths, n_pts
