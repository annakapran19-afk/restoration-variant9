import argparse
import csv
import glob
import json
import os
import time

import numpy as np
import cv2

from src import figures, spatial, wavelet, morphology, experiments
from src.restoration import restore
from src.metrics import psnr, ssim
from src.utils import (
    load_rgb,
    save_rgb,
    save_mask,
    rgb2gray,
    rgb2lab,
)


STAGE_LABELS = {
    "original": "Исходное изображение",
    "1_wavelet": "1. Вейвлет-шумоподавление",
    "2_bilateral": "2. Билатеральная фильтрация",
    "3_color": "3. Осторожная коррекция цветности",
    "4_homomorphic": "4. Гомоморфная фильтрация",
    "5_clahe": "5. CLAHE в Lab",
    "6_detail": "6. Выделение деталей (вейвлет)",
}


# Область увеличения для сравнения методов, порядок значений y0, y1, x0, x1
ZOOM_REGION = (0.35, 0.65, 0.35, 0.65)


def write_csv(path, rows):
    # Сохраняет таблицу результатов в CSV
    if rows:
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=list(rows[0].keys())
            )
            writer.writeheader()
            writer.writerows(rows)


def image_characteristics(img):
    # Описательные характеристики изображения
    lab = rgb2lab(img)
    L = lab[..., 0] / 100.0
    chroma = np.sqrt(
        lab[..., 1] ** 2 + lab[..., 2] ** 2
    )

    return {
        "mean_luminance": float(np.mean(L)),
        "luminance_std": float(np.std(L)),
        "mean_chroma": float(np.mean(chroma)),
    }


def process(path, out_root, max_side):
    # Обработка одного изображения и сохранение результатов

    name = os.path.splitext(
        os.path.basename(path)
    )[0]

    out = os.path.join(out_root, name)

    imgs, cmp_, plots, tabs = (
        os.path.join(out, folder)
        for folder in (
            "images",
            "comparisons",
            "plots",
            "tables",
        )
    )

    for folder in (imgs, cmp_, plots, tabs):
        os.makedirs(folder, exist_ok=True)

    started = time.time()

    print(f"\n=== {name} ===")

    original = load_rgb(path, max_side)

    # Основной алгоритм реставрации
    stages, aux = restore(original)

    # Сохранение исходного и промежуточных изображений
    save_rgb(
        os.path.join(imgs, "00_original.png"),
        original
    )

    stage_files = {
        "1_wavelet": "01_wavelet_denoised.png",
        "2_bilateral": "02_bilateral_denoised.png",
        "3_color": "03_color_restored.png",
        "4_homomorphic": "04_homomorphic.png",
        "5_clahe": "05_clahe.png",
        "6_detail": "06_detail_enhanced.png",
    }

    for key, filename in stage_files.items():
        save_rgb(
            os.path.join(imgs, filename),
            stages[key]
        )

    # Результат после CLAHE
    restored = stages["5_clahe"]

    # Конечный результат после всех шести этапов
    enhanced = stages["6_detail"]

    # Сохранение результатов для следующих этапов
    save_rgb(
        os.path.join(imgs, "02_restored.png"),
        restored
    )

    save_rgb(
        os.path.join(imgs, "03_enhanced.png"),
        enhanced
    )

    # Расчет PSNR, SSIM и характеристик изображений
    stage_rows = []
    characteristics = []

    for key, image in stages.items():

        p_value = psnr(original, image)

        row = {
            "stage": STAGE_LABELS[key],

            "psnr_vs_input_db": (
                round(p_value, 3)
                if np.isfinite(p_value)
                else None
            ),

            "ssim_vs_input": round(
                ssim(original, image),
                4
            ),
        }

        stage_rows.append(row)

        characteristics.append({
            "stage": STAGE_LABELS[key],
            **image_characteristics(image),
        })

        p_label = (
            f"{row['psnr_vs_input_db']:6.2f}"
            if row["psnr_vs_input_db"] is not None
            else "   —  "
        )

        print(
            f"  {STAGE_LABELS[key]:34s} "
            f"PSNR-вход {p_label}  "
            f"SSIM-вход {row['ssim_vs_input']:.4f}"
        )

    write_csv(
        os.path.join(tabs, "similarity_to_input.csv"),
        stage_rows
    )

    write_csv(
        os.path.join(tabs, "image_characteristics.csv"),
        characteristics
    )

    # Сравнение до и после обработки
    figures.overview_art(
        os.path.join(cmp_, "01_overview_before_after.png"),
        original,
        restored,
        enhanced
    )

    # Стадии обработки в полном масштабе
    figures.stages_grid(
        os.path.join(cmp_, "02_pipeline_stages.png"),
        stages,
        STAGE_LABELS
    )

    figures.plot_stage_metrics(
        os.path.join(plots, "01_similarity_to_input.png"),
        stage_rows,
        f"({name})"
    )

    # Частотный анализ ДПФ и фильтрация
    figures.fft_analysis_images(
        os.path.join(cmp_, "04_fft_frequency_analysis.png"),
        original
    )

    figures.filters_images(
        os.path.join(cmp_, "05_lowpass_highpass.png"),
        original,
        d0_frac=0.04
    )

    figures.homomorphic_images(
        os.path.join(cmp_, "06_homomorphic_before_after.png"),
        stages["3_color"],
        stages["4_homomorphic"],
        d0_frac=0.04
    )

    # Глобальная эквализация для сравнения
    global_eq = spatial.hist_equalization_lab(
        stages["4_homomorphic"]
    )

    figures.clahe_images(
        os.path.join(cmp_, "07_clahe_comparison.png"),
        stages["4_homomorphic"],
        stages["5_clahe"],
        global_eq
    )

    figures.plot_filter_profiles(
        os.path.join(plots, "02_filter_profiles.png"),
        original.shape[:2],
        0.04,
        aux["homo_H"]
    )

    figures.plot_histograms(
        os.path.join(plots, "03_luminance_histograms.png"),
        stages["3_color"],
        stages["4_homomorphic"],
        stages["5_clahe"],
        global_eq
    )

    # Сравнение методов шумоподавления
    denoise_rows, denoise_outputs, noisy = (
        experiments.denoise_comparison(original)
    )

    for row in denoise_rows:
        for key in ("psnr", "ssim", "edge_ssim"):
            row[key] = round(row[key], 4)

    write_csv(
        os.path.join(tabs, "denoise_comparison.csv"),
        denoise_rows
    )

    figures.denoise_images(
        os.path.join(cmp_, "08_denoise_methods.png"),
        original,
        denoise_outputs,
        box=ZOOM_REGION
    )

    figures.plot_denoise_metrics(
        os.path.join(plots, "04_denoise_metrics.png"),
        denoise_rows
    )

    # Вейвлет-разложение и энергия поддиапазонов
    gray = rgb2gray(original)

    compressed = wavelet.compress_keep_fraction(
        gray,
        0.05,
        level=3
    )

    figures.wavelet_images(
        os.path.join(cmp_, "09_wavelet_transform.png"),
        gray,
        compressed
    )

    energies = wavelet.subband_energies(
        gray,
        level=4
    )

    # Морфологический анализ кракелюра
    binary_original, skeleton_original = (
        morphology.crack_network(original)
    )

    binary_restored, skeleton_restored = (
        morphology.crack_network(restored)
    )

    crack_stats = {
        "input": morphology.crack_stats(
            skeleton_original,
            binary_original
        ),

        "processed": morphology.crack_stats(
            skeleton_restored,
            binary_restored
        ),
    }

    # Гранулометрический анализ
    radii, _, granulometry_input = (
        morphology.granulometry(gray)
    )

    _, _, granulometry_processed = (
        morphology.granulometry(
            rgb2gray(restored)
        )
    )

    figures.morphology_images(
        os.path.join(cmp_, "10_morphology_crack_analysis.png"),
        original,
        restored,
        skeleton_original,
        skeleton_restored,
        ZOOM_REGION
    )

    figures.plot_granulometry(
        os.path.join(plots, "05_granulometry.png"),
        radii,
        {
            "исходное": granulometry_input,
            "обработанное": granulometry_processed,
        }
    )

    save_mask(
        os.path.join(imgs, "crack_skeleton_original.png"),
        skeleton_original
    )

    # Сегментация методом водораздела
    labels, otsu_thresholds = (
        morphology.watershed_segmentation(restored)
    )

    regions = sorted(
        morphology.region_table(
            labels,
            morphology.luminance(restored)
        ),
        key=lambda item: -item["area_px"]
    )[:20]

    write_csv(
        os.path.join(tabs, "regions.csv"),
        regions
    )

    figures.segmentation_images(
        os.path.join(cmp_, "11_watershed_segmentation.png"),
        restored,
        labels
    )

    region_mask = (
        labels.astype(np.float32)
        / max(int(labels.max()), 1)
    )

    save_rgb(
        os.path.join(imgs, "segmentation_regions.png"),
        region_mask
    )

    # Сводные данные
    result = {
        "image": name,

        "size_hw": list(original.shape[:2]),

        "pipeline": list(STAGE_LABELS.values()),

        "stage_similarity_to_input": stage_rows,

        "stage_characteristics": characteristics,

        "denoise_comparison": denoise_rows,

        "wavelet_noise_sigma_estimate_before": float(
            aux["wavelet_noise_sigma_before"]
        ),

        "wavelet_noise_sigma_estimate_after_wavelet": float(
            aux["wavelet_noise_sigma_after"]
        ),

        "wavelet_subband_energies": energies,

        "morphology_crack_statistics": crack_stats,

        "otsu_thresholds": [
            float(value)
            for value in otsu_thresholds
        ],

        "n_regions": int(
            len(np.unique(labels)) - 1
        ),

        "seconds": round(
            time.time() - started,
            1
        ),
    }

    with open(
        os.path.join(out, "metrics.json"),
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            result,
            file,
            ensure_ascii=False,
            indent=2
        )

    print(
        f"  Готово за {result['seconds']} с. "
        f"Результаты: {out}"
    )

    return result, energies, stage_rows


def main():

    parser = argparse.ArgumentParser(
        description="Улучшение цифровых копий произведений искусства"
    )

    parser.add_argument(
        "--data",
        default="data",
        help="Папка с исходными изображениями"
    )

    parser.add_argument(
        "--out",
        default="results",
        help="Папка для результатов"
    )

    parser.add_argument(
        "--max-side",
        type=int,
        default=1200,
        help="Максимальная длина стороны изображения; 0 — без уменьшения"
    )

    args = parser.parse_args()

    paths = sorted(
        path
        for extension in ("*.jpg", "*.jpeg", "*.png")
        for path in glob.glob(
            os.path.join(args.data, extension)
        )
    )

    if not paths:
        raise SystemExit(
            f"В папке {args.data} "
            "не найдены изображения JPG/JPEG/PNG"
        )

    max_side = (
        args.max_side
        if args.max_side > 0
        else 10**9
    )

    all_energies = {}
    all_rows = {}

    for path in paths:

        result, energy, rows = process(
            path,
            args.out,
            max_side
        )

        all_energies[result["image"]] = energy
        all_rows[result["image"]] = rows

    summary = os.path.join(
        args.out,
        "summary"
    )

    os.makedirs(
        summary,
        exist_ok=True
    )

    figures.plot_texture_energy(
        os.path.join(summary, "texture_energy.png"),
        all_energies
    )

    figures.plot_summary(
        os.path.join(summary, "similarity_to_input.png"),
        all_rows
    )

    print(
        "\nВсе результаты сохранены в:",
        args.out
    )


if __name__ == "__main__":
    main()
