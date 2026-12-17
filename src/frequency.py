# Частотная обработка 
import cv2
import numpy as np


def fft2c(channel):
    return np.fft.fftshift(np.fft.fft2(channel))


def ifft2c(F):
    return np.real(np.fft.ifft2(np.fft.ifftshift(F)))


def log_spectrum(channel):
    # log(1+|F|)  для визуализации 
    return np.log1p(np.abs(fft2c(channel)))


def dist_grid(shape):
    # D(u,v)  расстояние  от центра спектра
    h, w = shape
    u = np.arange(h) - h // 2
    v = np.arange(w) - w // 2
    return np.sqrt(u[:, None] ** 2 + v[None, :] ** 2)


# передаточные функции
def lowpass(shape, d0, kind="gaussian", n=2):
    D = dist_grid(shape)
    if kind == "ideal":
        return (D <= d0).astype(np.float32)
    if kind == "butterworth":
        return (1.0 / (1.0 + (D / d0) ** (2 * n))).astype(np.float32)
    return np.exp(-(D ** 2) / (2 * d0 ** 2)).astype(np.float32)   


def highpass(shape, d0, kind="gaussian", n=2):
    return 1.0 - lowpass(shape, d0, kind, n)


def apply_filter(channel, H):
    return ifft2c(fft2c(channel) * H)


def apply_filter_rgb(img, H):
    return np.stack([apply_filter(img[..., c], H) for c in range(3)], axis=2)


#гомоморфная фильтрация 
def srgb_to_linear(rgb):
    # Преобразует sRGB [0,1] в линейный RGB по стандартной передаточной кривой
    rgb = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
    return np.where(
        rgb <= 0.04045,
        rgb / 12.92,
        ((rgb + 0.055) / 1.055) ** 2.4,
    ).astype(np.float32)


def linear_to_srgb(rgb_linear):
    #Преобразует линейный RGB [0,1] обратно в sRGB
    rgb_linear = np.clip(np.asarray(rgb_linear, dtype=np.float32), 0.0, 1.0)
    return np.where(
        rgb_linear <= 0.0031308,
        12.92 * rgb_linear,
        1.055 * np.power(rgb_linear, 1.0 / 2.4) - 0.055,
    ).astype(np.float32)


def rgb_luminance_linear(img):
    # Линейная яркость Y из sRGB
    linear = srgb_to_linear(img)
    return (0.2126 * linear[..., 0] +
            0.7152 * linear[..., 1] +
            0.0722 * linear[..., 2]).astype(np.float32)


def homomorphic_filter(Y, gamma_l=0.80, gamma_h=1.20, c=1.0, d0_frac=0.04):
    # Гомоморфная фильтрация линейной яркости Y в диапазоне [0,1]
    Y = np.clip(np.asarray(Y, dtype=np.float32), 0.0, 1.0)
    eps = 1e-6
    logY = np.log(np.maximum(Y, eps))
    d0 = max(float(d0_frac) * max(Y.shape), 1e-6)
    D = dist_grid(Y.shape)
    H = ((gamma_h - gamma_l) *
         (1.0 - np.exp(-float(c) * (D ** 2) / (d0 ** 2))) + gamma_l)
    filtered_log = ifft2c(fft2c(logY) * H)
    Y_filtered = np.exp(filtered_log)
    Y_filtered = np.clip(Y_filtered, 0.0, None)
    mean_before = float(Y.mean())
    mean_after = float(Y_filtered.mean())
    if mean_after > eps:
        Y_filtered *= mean_before / mean_after
    return np.clip(Y_filtered, 0.0, 1.0).astype(np.float32), H.astype(np.float32)


def homomorphic_rgb(img, strength=0.50, **kw):
    # Гомоморфная коррекция яркости с сохранением цветности
    source = np.clip(np.asarray(img, dtype=np.float32), 0.0, 1.0)
    linear_rgb = srgb_to_linear(source)
    Y = (0.2126 * linear_rgb[..., 0] +
         0.7152 * linear_rgb[..., 1] +
         0.0722 * linear_rgb[..., 2]).astype(np.float32)

    Y_filtered, H = homomorphic_filter(Y, **kw)
    alpha = float(np.clip(strength, 0.0, 1.0))
    Y_target = (1.0 - alpha) * Y + alpha * Y_filtered

    eps = 1e-6
    gain = (Y_target + eps) / (Y + eps)
    corrected_linear = np.clip(linear_rgb * gain[..., None], 0.0, 1.0)
    return linear_to_srgb(corrected_linear), H
