#ввод/вывод и преобразования цветовых пространств
import os
import cv2
import numpy as np


def load_rgb(path, max_side=1200):
    # Читает изображение, при необходимости уменьшает 
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        rgb = cv2.resize(rgb, (int(round(w * s)), int(round(h * s))),
                         interpolation=cv2.INTER_AREA)
    return rgb.astype(np.float32) / 255.0


def save_rgb(path, img):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    out = (np.clip(img, 0, 1) * 255.0 + 0.5).astype(np.uint8)
    if out.ndim == 3:
        out = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, out)


def save_mask(path, mask):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    cv2.imwrite(path, (mask > 0).astype(np.uint8) * 255)


def rgb2lab(img):
    # RGB [0,1] -> Lab (L в диапазоне 0..100, a и b примерно -128..127)
    return cv2.cvtColor(np.clip(img, 0, 1).astype(np.float32), cv2.COLOR_RGB2Lab)


def lab2rgb(lab):
    return np.clip(cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_Lab2RGB), 0, 1)


def rgb2gray(img):
    return cv2.cvtColor(np.clip(img, 0, 1).astype(np.float32), cv2.COLOR_RGB2GRAY)


def crop(img, box):
    h, w = img.shape[:2]
    y0, y1, x0, x1 = box
    return img[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
