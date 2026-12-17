# Обработка в пространственной области 
import cv2
import numpy as np
from .utils import rgb2lab, lab2rgb

# Точечные операции  s = T(r)  зависят от яркости пикселя
def gamma_correction(img, gamma):
    # s = r^gamma. gamma<1 осветляет тени, gamma>1 затемняет
    return np.power(np.clip(img, 0, 1), gamma)


def hist_equalization_lab(img):
    # Глобальная эквализация гистограммы канала L: s = CDF(r)
    lab = rgb2lab(img)
    L8 = np.clip(lab[..., 0] / 100 * 255, 0, 255).astype(np.uint8)
    lab[..., 0] = cv2.equalizeHist(L8).astype(np.float32) / 255 * 100
    return lab2rgb(lab)


def clahe_lab(img, clip_limit=2.0, tiles=8, blend=1.0):
    # CLAHE в пространстве Lab
    lab = rgb2lab(img)
    L8 = np.clip(lab[..., 0] / 100 * 255 + 0.5, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tiles, tiles))
    Lc = clahe.apply(L8).astype(np.float32) / 255 * 100
    lab[..., 0] = (1 - blend) * lab[..., 0] + blend * Lc
    return lab2rgb(lab)


def bilateral_lab(img, d=7, sigma_color=8.0, sigma_space=3.0, strength=0.30):
    # Совместная билатеральная фильтрация цветового вектора Lab
    lab = rgb2lab(np.clip(img, 0, 1)).astype(np.float32)
    filtered = cv2.bilateralFilter(
        lab, d=int(d), sigmaColor=float(sigma_color), sigmaSpace=float(sigma_space)
    )
    alpha = float(np.clip(strength, 0.0, 1.0))
    if alpha == 0.0:
        return np.clip(img, 0, 1).astype(np.float32).copy()
    blended = (1.0 - alpha) * lab + alpha * filtered
    return lab2rgb(blended)


# Линейная и нелинейная фильтрация
def gaussian_filter(img, sigma):
    # Свертка с ядром G(x,y) = exp(-(x^2+y^2)/(2σ^2)) / (2πσ^2) Линейный, размывает границы
    return cv2.GaussianBlur(img, (0, 0), sigma)


def median_filter(img, ksize=5):
    #Нелинейный медиана окна
    u8 = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
    return cv2.medianBlur(u8, ksize).astype(np.float32) / 255


def bilateral_filter(img, d=9, sigma_color=0.10, sigma_space=5.0):
    # Билатеральный фильтр 
    return cv2.bilateralFilter(np.clip(img, 0, 1).astype(np.float32),
                               d, sigma_color, sigma_space)



def perona_malik(img, n_iter=15, kappa=0.08, gamma=0.2):
    # Анизотропная диффузия Перони–Малика
    u = np.clip(img, 0, 1).astype(np.float32).copy()
    for _ in range(n_iter):
        p = np.pad(u, ((1, 1), (1, 1), (0, 0)), mode="edge")
        dn = p[:-2, 1:-1] - u
        ds = p[2:, 1:-1] - u
        de = p[1:-1, 2:] - u
        dw = p[1:-1, :-2] - u
        cn, cs = 1 / (1 + (dn / kappa) ** 2), 1 / (1 + (ds / kappa) ** 2)
        ce, cw = 1 / (1 + (de / kappa) ** 2), 1 / (1 + (dw / kappa) ** 2)
        u = u + gamma * (cn * dn + cs * ds + ce * de + cw * dw)
    return u
