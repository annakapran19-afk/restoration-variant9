#Математическая морфология и сегментация 
import warnings
import cv2
import numpy as np
from skimage import measure, morphology, filters, segmentation
from .utils import rgb2lab

warnings.filterwarnings("ignore", category=FutureWarning)


def disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def luminance(img):
    return (rgb2lab(img)[..., 0] / 100).astype(np.float32)


# сеть кракелюра (трещины краски) 
def crack_network(img, r=2, lo=0.02, hi=0.06, min_size=40):
    L = luminance(img)
    L = cv2.GaussianBlur(L, (0, 0), 0.7)
    # Преобразование Black-Hat BTH = (L • B) - L выделяет тонкие темные трещины кракелюра
    bth = cv2.morphologyEx(L, cv2.MORPH_BLACKHAT, disk(r))
    binary = (bth > lo) & (bth < hi)
    binary = morphology.remove_small_objects(binary, min_size)
     # Скелетизация утоньшает трещины до линий толщиной в 1 пиксель 
    skel = morphology.skeletonize(binary)
    return binary.astype(np.uint8) * 255, skel.astype(np.uint8) * 255


def crack_stats(skel, binary):
    lab = measure.label(skel > 0, connectivity=2)
    props = measure.regionprops(lab)
    area = skel.size
    return {
        "crack_segments": int(len(props)),
        "skeleton_length_px": int((skel > 0).sum()),
        "crack_density_px_per_kpx2": float((skel > 0).sum() / area * 1_000_000),
        "crack_area_fraction": float((binary > 0).mean()),
    }


# гранулометрия 
def granulometry(gray, radii=range(1, 21, 1)):
    gray = gray.astype(np.float32)
    v0 = gray.sum()
    vols = [v0]
    for r in radii:
        vols.append(cv2.morphologyEx(gray, cv2.MORPH_OPEN, disk(int(r))).sum())
    vols = np.array(vols)
    spectrum = -np.diff(vols) / v0
    return list(radii), vols / v0, spectrum


# сегментация водоразделом с маркерами 
def watershed_segmentation(img, n_classes=3, blur_sigma=4, erode_r=6, min_area_frac=0.004):
    L = luminance(img)
    Ls = cv2.GaussianBlur(L, (0, 0), blur_sigma)
    thr = filters.threshold_multiotsu(Ls, classes=n_classes)
    cls = np.digitize(Ls, bins=thr)
    markers = np.zeros(L.shape, np.int32)
    nxt = 1
    for c in range(n_classes):
        m = cv2.erode((cls == c).astype(np.uint8), disk(erode_r))
        lab = measure.label(m)
        for k in range(1, lab.max() + 1):
            comp = lab == k
            if comp.sum() >= 30:
                markers[comp] = nxt
                nxt += 1
   # Сегментация методом водораздела от внутренних маркеров Отсу по рельефу градиента Собеля
    grad = filters.sobel(Ls)
    labels = segmentation.watershed(grad, markers)
    # убираем совсем мелкие области
    out = np.zeros_like(labels)
    k = 1
    for p in measure.regionprops(labels):
        if p.area >= min_area_frac * L.size:
            out[labels == p.label] = k
            k += 1
    return out, thr


def region_table(labels, gray):
    # Количественные характеристики областей 
    rows = []
    for p in measure.regionprops(labels, intensity_image=gray):
        per = p.perimeter if p.perimeter > 0 else 1.0
        rows.append({
            "label": int(p.label),
            "area_px": int(p.area),
            "perimeter_px": round(float(per), 1),
            "compactness": round(float(4 * np.pi * p.area / per ** 2), 3),
            "orientation_deg": round(float(np.degrees(p.orientation)), 1),
            "eccentricity": round(float(p.eccentricity), 3),
            "mean_L": round(float(p.mean_intensity), 3),
        })
    return rows
