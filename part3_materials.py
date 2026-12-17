# Подготовка материалов для 3D
import glob
import json
import os
import warnings

warnings.filterwarnings("ignore")
from src import materials, morphology
from src.utils import load_rgb, save_rgb, save_mask


def main(results="results"):
    folders = sorted(glob.glob(os.path.join(results, "*", "images")))
    if not folders:
        raise SystemExit(f"Не найдены папки images в {results}. Сначала запустите part2_pipeline.py")

    for folder in folders:
        base = os.path.dirname(folder)
        name = os.path.basename(base)
        output = os.path.join(base, "materials")
        os.makedirs(output, exist_ok=True)

        original = load_rgb(os.path.join(folder, "00_original.png"), 10**9)
        restored = load_rgb(os.path.join(folder, "03_enhanced.png"), 10**9)

        save_rgb(os.path.join(output, "albedo_before.png"), original)
        save_rgb(os.path.join(output, "albedo_after.png"), restored)

        height = materials.height_map(restored)
        save_rgb(os.path.join(output, "height_map.png"), height)
        save_rgb(os.path.join(output, "normal_map.png"), materials.normal_map(height))

        crack_mask, _ = morphology.crack_network(original)
        save_rgb(os.path.join(output, "roughness_map.png"), materials.roughness_map(crack_mask))
        save_mask(os.path.join(output, "mask_cracks.png"), crack_mask)

        labels, _ = morphology.watershed_segmentation(restored)
        region_image = labels.astype("float32") / max(int(labels.max()), 1)
        save_rgb(os.path.join(output, "mask_regions.png"), region_image)
        n_paths, n_points = materials.regions_to_svg(labels, os.path.join(output, "contours.svg"))

        info = {
            "svg_paths": n_paths,
            "svg_vertices": n_points,
            "crack_pixels": int((crack_mask > 0).sum()),
        }
        with open(os.path.join(output, "materials_info.json"), "w", encoding="utf-8") as file:
            json.dump(info, file, ensure_ascii=False, indent=2)
        print(f"{name}: материалы сохранены в {output}; SVG: {n_paths} контуров, {n_points} вершин")


if __name__ == "__main__":
    main()
