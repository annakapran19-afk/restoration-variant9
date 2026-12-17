import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pywt
from . import frequency
from .utils import rgb2lab, crop

plt.rcParams.update({"font.size": 10, "axes.titlesize": 11})
DPI = 130


def _save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def _grid(path, items, ncols, cell=(4.2, 4.6)):
     # Формирует сетку изображений с подписями и сохраняет в файл
    nrows = int(np.ceil(len(items) / ncols))
    fig, axs = plt.subplots(nrows, ncols, figsize=(cell[0] * ncols, cell[1] * nrows))
    axs = np.atleast_1d(axs).ravel()
    for ax in axs:
        ax.axis("off")
    for ax, it in zip(axs, items):
        img, title = it[0], it[1]
        cmap = it[2] if len(it) > 2 else None
        if np.issubdtype(np.asarray(img).dtype, np.floating):
            img = np.clip(img, 0, 1)
        ax.imshow(img, cmap=cmap, vmin=0 if cmap else None, vmax=1 if cmap else None)
        ax.set_title(title)
    fig.tight_layout()
    _save(fig, path)


#  Изображения
def overview_art(path, orig, restored, enhanced):
    _grid(path, [(orig, "Исходная цифровая копия"),
                 (restored, "После шумоподавления и коррекции"),
                 (enhanced, "После выделения деталей")], 3, (4.6, 5.6))


def fft_analysis_images(path, img):
    # Иллюстрация ДПФ, амплитудный спектр, низкие и высокие частоты
    from .utils import rgb2gray
    gray = rgb2gray(img)
    spectrum = frequency.log_spectrum(gray)
    d0 = 0.04 * max(gray.shape)
    lp = frequency.apply_filter(gray, frequency.lowpass(gray.shape, d0, "gaussian"))
    hp = frequency.apply_filter(gray, frequency.highpass(gray.shape, d0, "gaussian"))
    vmax = np.percentile(spectrum, 99.8)
    _grid(path, [(gray, "Исходная яркость", "gray"),
                 (spectrum / max(float(vmax), 1e-8), "Спектр ДПФ: log(1 + |F|)", "magma"),
                 (np.clip(lp, 0, 1), "Низкие частоты: плавные изменения", "gray"),
                 (np.clip(0.5 + 2.5 * hp, 0, 1), "Высокие частоты: границы и детали", "gray")],
          4, (4.0, 4.8))


def stages_grid(path, stages, labels):
    _grid(path, [(img, labels[k]) for k, img in stages.items()], 3, (4.0, 4.4))


def filters_images(path, img, d0_frac=0.04):
    # Разделение линейной яркости на низкочастотную и высокочастотную 
    Y = frequency.rgb_luminance_linear(img)
    d0 = d0_frac * max(Y.shape)
    lp = frequency.apply_filter(Y, frequency.lowpass(Y.shape, d0, "gaussian"))
    hp = frequency.apply_filter(Y, frequency.highpass(Y.shape, d0, "gaussian"))
    _grid(path, [(Y, "Линейная яркость Y", "gray"),
                 (np.clip(lp, 0, 1), f"Низкочастотная часть (Гаусс, D0={d0:.0f})", "gray"),
                 (np.clip(hp * 3 + 0.5, 0, 1), "Высокочастотная часть (×3)", "gray")],
          3, (4.4, 5.2))


def homomorphic_images(path, before, after, d0_frac=0.04):
    # Сравнение изображения и его освещенности до и после гомоморфной фильтрации
    Y_before = frequency.rgb_luminance_linear(before)
    Y_after = frequency.rgb_luminance_linear(after)
    d0 = d0_frac * max(Y_before.shape)
    low_before = frequency.apply_filter(
        Y_before, frequency.lowpass(Y_before.shape, d0)
    )
    low_after = frequency.apply_filter(
        Y_after, frequency.lowpass(Y_after.shape, d0)
    )
    _grid(path, [(before, "До гомоморфной фильтрации"), (after, "После"),
                 (np.clip(low_before, 0, 1), "Линейная яркость: НЧ до", "gray"),
                 (np.clip(low_after, 0, 1), "Линейная яркость: НЧ после", "gray")],
          4, (4.0, 5.0))


def clahe_images(path, before, clahe_img, glob_eq):
       # Сравнение глобальной эквализации гистограммы и локального метода CLAHE
    _grid(path, [(before, "Без коррекции"), (glob_eq, "Глобальная эквализация"),
                 (clahe_img, "CLAHE (смешанный)")], 3, (4.4, 5.2))


def denoise_images(path, img, outputs, box=(0.22, 0.42, 0.35, 0.70)):
        # Сравнение увеличенных фрагментов
    items = [(crop(img, box), "Оригинал")] + [(crop(v, box), k) for k, v in outputs.items()]
    _grid(path, items, 3, (4.6, 3.6))


def morphology_images(path, orig, rest, skel_o, skel_r, box):
    # Наложение скелета сети кракелюра
    def overlay(im, sk):
        c = crop(im, box).copy()
        c[crop(sk, box) > 0] = (1, 0.1, 0.1)
        return c
    _grid(path, [(crop(orig, box), "Оригинал (фрагмент)"),
                 (overlay(orig, skel_o), "Оригинал: скелет кракелюра (красный)"),
                 (overlay(rest, skel_r), "Восстановленное: скелет кракелюра")], 3, (4.6, 4.0))


def segmentation_images(path, rest, labels):
       # Границы и цветовые карты после сегментации водоразделом
    from skimage.segmentation import mark_boundaries
    from skimage.color import label2rgb
    _grid(path, [(rest, "Восстановленное изображение"),
                 (mark_boundaries(rest, labels, color=(1, 1, 0), mode="thick"),
                  "Границы областей (водораздел с маркерами)"),
                 (label2rgb(labels, image=rest, alpha=0.45, bg_label=0), "Области")],
          3, (4.6, 5.8))


def wavelet_images(path, gray, comp_img):
    # Визуализация вейвлет-коэффициентов
    arr, _ = pywt.coeffs_to_array(pywt.wavedec2(gray, "sym4", level=2))
    _grid(path, [(gray, "Исходная яркость", "gray"),
                 (np.log1p(np.abs(arr) * 30) / np.log1p(np.abs(arr).max() * 30),
                  "Коэффициенты DWT sym4, 2 уровня (log)", "magma"),
                 (np.clip(comp_img, 0, 1), "Реконструкция из 5% коэффициентов", "gray")],
          3, (4.6, 5.2))


# Графики
def plot_stage_metrics(path, rows, title=""):
    # PSNR/SSIM относительно исходного изображения
    short = {
        "Исходное изображение": "Исходное",
        "1. Вейвлет-шумоподавление": "1. Вейвлет",
        "2. Билатеральная фильтрация": "2. Bilateral",
        "3. Осторожная коррекция цветности": "3. Цвет",
        "4. Гомоморфная фильтрация": "4. Гомоморф.",
        "5. CLAHE в Lab": "5. CLAHE",
        "6. Выделение деталей (вейвлет)": "6. Детали",
    }
    names = [short.get(r["stage"], r["stage"]) for r in rows]
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.6))
    psnr_key = "psnr_vs_input_db" if "psnr_vs_input_db" in rows[0] else "psnr"
    ssim_key = "ssim_vs_input" if "ssim_vs_input" in rows[0] else "ssim"
    axs[0].plot(names, [np.nan if r[psnr_key] is None else r[psnr_key] for r in rows], "o-")
    axs[0].set_title("PSNR относительно исходника, дБ")
    axs[0].set_ylabel("дБ")
    axs[1].plot(names, [np.nan if r[ssim_key] is None else r[ssim_key] for r in rows], "o-", color="tab:orange")
    axs[1].set_title("SSIM относительно исходника")
    for ax in axs:
        ax.grid(alpha=.3)
        ax.tick_params(axis="x", rotation=20)
        for label in ax.get_xticklabels():
            label.set_ha("right")
            label.set_rotation_mode("anchor")
    note = (title or "").strip()
    if note:
        fig.suptitle(note, fontsize=9, y=1.02, color="0.35")
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.22)
    _save(fig, path)

def plot_filter_profiles(path, shape, d0_frac, H_homo):
      # Частотные профили фильтров Гаусса, Баттерворта, гомоморфного фильтра
    d0 = d0_frac * max(shape)
    D = np.arange(0, 200)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    axs[0].plot(D, np.exp(-D ** 2 / (2 * d0 ** 2)), label="НЧ Гаусс")
    axs[0].plot(D, 1 - np.exp(-D ** 2 / (2 * d0 ** 2)), label="ВЧ Гаусс")
    axs[0].plot(D, 1 / (1 + (D / d0) ** 4), "--", label="НЧ Баттерворт, n=2")
    axs[0].plot(D, (D <= d0).astype(float), ":", label="НЧ идеальный")
    axs[0].set_title(f"Передаточные функции H(D), D0={d0:.0f}"); axs[0].set_xlabel("D(u,v)")
    axs[0].legend(); axs[0].grid(alpha=.3)
    cx = H_homo.shape[1] // 2
    axs[1].plot(H_homo[H_homo.shape[0] // 2, cx:cx + 200])
    axs[1].set_title("Профиль гомоморфного фильтра H(u,v)"); axs[1].set_xlabel("D(u,v)")
    axs[1].grid(alpha=.3)
    fig.tight_layout(); _save(fig, path)


def plot_histograms(path, before_h, after_h, clahe_img, geq_img):
    # Гистограммы распределения яркости после гомоморфной фильтрации и CLAHE
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    for im, lab in ((before_h, "до гомоморфной"), (after_h, "после гомоморфной")):
        axs[0].hist(frequency.rgb_luminance_linear(im).ravel(), 100,
                    alpha=.55, density=True, label=lab)
    axs[0].set_title("Гистограмма линейной яркости Y: гомоморфная фильтрация")
    axs[0].legend()
    for im, lab in ((after_h, "без коррекции"), (geq_img, "глобальная эквализация"),
                    (clahe_img, "CLAHE")):
        axs[1].hist((rgb2lab(im)[..., 0] / 100).ravel(), 100,
                    alpha=.5, density=True, label=lab)
    axs[1].set_title("Гистограмма Lab L*: глобальная эквализация и CLAHE")
    axs[1].legend()
    axs[0].set_xlim(0, 1); axs[0].set_xlabel("Y (0..1)")
    axs[1].set_xlim(0, 1); axs[1].set_xlabel("L* (0..1)")
    fig.tight_layout(); _save(fig, path)


def plot_denoise_metrics(path, rows):
     # Столбчатые диаграммы метрик PSNR, SSIM, edge_ssim 
    names = [r["method"] for r in rows]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, key, t in zip(axs, ("psnr", "ssim", "edge_ssim"),
                          ("PSNR, дБ", "SSIM", "SSIM в окрестности границ")):
        ax.bar(range(len(rows)), [r[key] for r in rows],
               color=["gray"] + ["tab:blue"] * (len(rows) - 1))
        ax.set_xticks(range(len(rows))); ax.set_xticklabels(names, rotation=35, ha="right")
        ax.set_title(t); ax.grid(alpha=.3, axis="y")
    fig.tight_layout(); _save(fig, path)


def plot_granulometry(path, radii, spec_dict):
    # Графики гранулометрического спектра
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for nm, sp in spec_dict.items():
        ax.plot(radii, sp, "o-", ms=3, label=nm)
    ax.set_title("Гранулометрический спектр −dV/dr")
    ax.set_xlabel("радиус диска r, px"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); _save(fig, path)


def plot_texture_energy(path, energies):
   # Диаграмма распределения энергии вейвлет-деталей
    levels = ["L1", "L2", "L3", "L4"]
    fig, axs = plt.subplots(1, len(energies), figsize=(6.5 * len(energies), 4), sharey=True)
    axs = np.atleast_1d(axs)
    for ax, (nm, e) in zip(axs, energies.items()):
        x = np.arange(len(levels)); wdt = 0.25
        for i, (lab, col) in enumerate(zip(("Гориз. (cH)", "Верт. (cV)", "Диаг. (cD)"),
                                           ("tab:blue", "tab:green", "tab:red"))):
            ax.bar(x + (i - 1) * wdt, [e[l][i] * 100 for l in levels], wdt, label=lab, color=col)
        ax.set_xticks(x); ax.set_xticklabels(["L1 (мелкий)", "L2", "L3", "L4 (крупный)"])
        ax.set_title(f"Энергия деталей: {nm}"); ax.grid(alpha=.3, axis="y")
    axs[0].set_ylabel("% энергии деталей"); axs[0].legend()
    fig.tight_layout(); _save(fig, path)


def plot_summary(path, all_rows):
    # Сводные графики PSNR и SSIM обработанных картин
    short = {
        "Исходное изображение": "Исходное",
        "1. Вейвлет-шумоподавление": "1. Вейвлет",
        "2. Билатеральная фильтрация": "2. Bilateral",
        "3. Осторожная коррекция цветности": "3. Цвет",
        "4. Гомоморфная фильтрация": "4. Гомоморф.",
        "5. CLAHE в Lab": "5. CLAHE",
        "6. Выделение деталей (вейвлет)": "6. Детали",
    }
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for nm, rows in all_rows.items():
        names = [short.get(r["stage"], r["stage"]) for r in rows]
        psnr_key = "psnr_vs_input_db" if "psnr_vs_input_db" in rows[0] else "psnr"
        ssim_key = "ssim_vs_input" if "ssim_vs_input" in rows[0] else "ssim"
        axs[0].plot(names, [np.nan if r[psnr_key] is None else r[psnr_key] for r in rows], "o-", label=nm)
        axs[1].plot(names, [np.nan if r[ssim_key] is None else r[ssim_key] for r in rows], "o-", label=nm)
    axs[0].set_title("PSNR относительно исходника, дБ")
    axs[0].set_ylabel("дБ")
    axs[1].set_title("SSIM относительно исходника")
    for ax in axs:
        ax.grid(alpha=.3)
        ax.legend()
        ax.tick_params(axis="x", rotation=20)
        for label in ax.get_xticklabels():
            label.set_ha("right")
            label.set_rotation_mode("anchor")
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.22)
    _save(fig, path)
