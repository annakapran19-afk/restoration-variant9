#Сборка двух рендеров в сравнение до/после
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

folder = sys.argv[1] if len(sys.argv) > 1 else "renders"
items = [
    ("before", "ДО: исходное изображение"),
    ("after", "ПОСЛЕ: обработанное изображение + PBR-карты"),
]
items = [(file_id, title) for file_id, title in items
         if os.path.exists(os.path.join(folder, f"gallery_{file_id}.png"))]
if len(items) != 2:
    raise SystemExit(f"В папке {folder} должны быть gallery_before.png и gallery_after.png")

fig, axes = plt.subplots(2, 1, figsize=(11, 12.4))
for axis, (file_id, title) in zip(axes, items):
    axis.imshow(mpimg.imread(os.path.join(folder, f"gallery_{file_id}.png")))
    axis.set_title(title)
    axis.axis("off")
fig.tight_layout()
output = os.path.join(folder, "compare_before_after.png")
fig.savefig(output, dpi=110)
print("Сохранено:", output)
