import math
import os
import sys
import bpy
from mathutils import Vector

# настройки
RESULTS_DIR = "results"
OUT_DIR = "renders"
SAMPLES, RES_X, RES_Y = 64, 1600, 900
PAINTING_HEIGHT_M = 1.35      # высота каждой картины, м
GAP_M = 0.7                   # расстояние между картинами, м
VARIANTS = {                  
    "before": ("albedo_before.png", False),
    "after": ("albedo_after.png", True),
}


def parse_cli():
    global RESULTS_DIR, OUT_DIR, SAMPLES, RES_X, RES_Y
    variant = "all"
    if "--" in sys.argv:
        a = sys.argv[sys.argv.index("--") + 1:]
        for i, t in enumerate(a):
            if t == "--results": RESULTS_DIR = a[i + 1]
            if t == "--out": OUT_DIR = a[i + 1]
            if t == "--variant": variant = a[i + 1]
            if t == "--samples": SAMPLES = int(a[i + 1])
            if t == "--width": RES_X = int(a[i + 1])
            if t == "--height": RES_Y = int(a[i + 1])
    return variant


def find_paintings():
      # Поиск папок в results/, для которых сгенерированы PBR-материалы
    names = []
    if os.path.isdir(RESULTS_DIR):
        for n in sorted(os.listdir(RESULTS_DIR)):
            if os.path.exists(os.path.join(RESULTS_DIR, n, "materials", "albedo_after.png")):
                names.append(n)
    if not names:
        raise SystemExit(f"Не найдены материалы в {RESULTS_DIR}. Сначала запустите part2_pipeline.py "
                         f"и part3_materials.py, либо укажите --results путь.")
    return names


# материалы 
def load_image(path, non_color=False):
    img = bpy.data.images.load(os.path.abspath(path), check_existing=True)
    if non_color:
        try:
            img.colorspace_settings.name = "Non-Color"
        except TypeError:
            img.colorspace_settings.name = "Non-Colour Data"
    return img


def get_principled(nt):
    for node in nt.nodes:
        if node.type == "BSDF_PRINCIPLED":
            return node
    node = nt.nodes.new("ShaderNodeBsdfPrincipled")
    out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
    if out is None:
        out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(node.outputs[0], out.inputs[0])
    return node


def socket(node, *names):
    for name in names:
        if name in node.inputs:
            return node.inputs[name]
    for inp in node.inputs:
        if getattr(inp, "identifier", "") in names:
            return inp
    raise KeyError(f"Ни один из входов {names} не найден у {node.type}")


def simple_material(name, color, roughness):
        # Материал для стен, пола и рам
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = get_principled(m.node_tree)
    socket(b, "Base Color").default_value = (*color, 1)
    socket(b, "Roughness").default_value = roughness
    return m


def painting_material(name, folder, albedo_file, use_maps):
    # Сборка PBR-материала картины
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = get_principled(nt)
    d = os.path.join(RESULTS_DIR, folder, "materials")

    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = load_image(os.path.join(d, albedo_file))
    tex.location = (-600, 300)
    nt.links.new(tex.outputs[0], socket(bsdf, "Base Color"))
    socket(bsdf, "Roughness").default_value = 0.6

    if use_maps:
        p_normal = os.path.join(d, "normal_map.png")
        p_height = os.path.join(d, "height_map.png")
        if os.path.exists(p_normal):
            normal_image = nt.nodes.new("ShaderNodeTexImage")
            normal_image.image = load_image(p_normal, True)
            normal_image.location = (-1000, -50)
            normal_node = nt.nodes.new("ShaderNodeNormalMap")
            normal_node.location = (-700, -50)
            socket(normal_node, "Strength").default_value = 0.35
            nt.links.new(normal_image.outputs[0], socket(normal_node, "Color"))
        if os.path.exists(p_height):
            height_image = nt.nodes.new("ShaderNodeTexImage")
            height_image.image = load_image(p_height, True)
            height_image.location = (-1000, -350)
            bump = nt.nodes.new("ShaderNodeBump")
            bump.location = (-350, -120)
            socket(bump, "Strength").default_value = 0.18
            socket(bump, "Distance").default_value = 0.035
            nt.links.new(height_image.outputs[0], socket(bump, "Height"))
            if os.path.exists(p_normal):
                nt.links.new(normal_node.outputs[0], socket(bump, "Normal"))
            nt.links.new(bump.outputs[0], socket(bsdf, "Normal"))
        elif os.path.exists(p_normal):
            nt.links.new(normal_node.outputs[0], socket(bsdf, "Normal"))

        p_roughness = os.path.join(d, "roughness_map.png")
        if os.path.exists(p_roughness):
            roughness_image = nt.nodes.new("ShaderNodeTexImage")
            roughness_image.image = load_image(p_roughness, True)
            roughness_image.location = (-650, -450)
            nt.links.new(roughness_image.outputs[0], socket(bsdf, "Roughness"))
    return mat, tex.image.size[0] / tex.image.size[1]


# геометрия зала, освещения и камеры
def clear_scene():
     # Очистка сцены от стандартных объектов перед сборкой зала
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.lights, bpy.data.cameras):
        for b in list(coll):
            coll.remove(b)


def add_box(name, size, loc, mat):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    o = bpy.context.active_object
    o.name, o.scale = name, size
    o.data.materials.append(mat)
    return o


def add_painting(name, x, mat, aspect, frame_mat):
     # Размещение холста с исходными пропорциями и сборка рамы
    h, w = PAINTING_HEIGHT_M, PAINTING_HEIGHT_M * aspect
    y_wall, zc = 3.0, 1.65
    bpy.ops.mesh.primitive_plane_add(size=1, location=(x, y_wall - 0.04, zc),
                                     rotation=(math.pi / 2, 0, 0))
    p = bpy.context.active_object
    p.name, p.scale = name, (w, h, 1)
    p.data.materials.append(mat)
    t = 0.07
    yf = y_wall - 0.04
    add_box(f"{name}_frame_top", (w + 2 * t, 0.06, t), (x, yf, zc + h / 2 + t / 2), frame_mat)
    add_box(f"{name}_frame_bottom", (w + 2 * t, 0.06, t), (x, yf, zc - h / 2 - t / 2), frame_mat)
    add_box(f"{name}_frame_left", (t, 0.06, h), (x - w / 2 - t / 2, yf, zc), frame_mat)
    add_box(f"{name}_frame_right", (t, 0.06, h), (x + w / 2 + t / 2, yf, zc), frame_mat)
    return Vector((x, yf, zc))


def add_spot(name, loc, target, energy=220):
      # Установка прожектора  
    ld = bpy.data.lights.new(name, "SPOT")
    ld.energy, ld.spot_size, ld.spot_blend, ld.shadow_soft_size = energy, math.radians(65), 0.5, 0.15
    o = bpy.data.objects.new(name, ld)
    bpy.context.collection.objects.link(o)
    o.location = loc
    o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()


def build_scene(variant):
     # сборка комнаты, картин, света, камеры и настроек рендера
    albedo_file, use_maps = VARIANTS[variant]
    clear_scene()
    names = find_paintings()

    wall = simple_material("wall", (0.78, 0.76, 0.72), 0.9)
    floor = simple_material("floor", (0.30, 0.22, 0.16), 0.45)
    frame = simple_material("frame", (0.16, 0.10, 0.05), 0.35)

    mats = [painting_material(f"{n}_mat", n, albedo_file, use_maps) for n in names]
    widths = [PAINTING_HEIGHT_M * a for _, a in mats]
    total = sum(widths) + GAP_M * (len(names) - 1)
    room_w = max(8.0, total + 3.0)
    cam_back = max(2.4, (total / 2 + 0.9) / math.tan(math.radians(32)))
    room_d = cam_back + 5.0

    add_box("room", (room_w, room_d, 3.5), (0, 3.0 - room_d / 2, 1.75), wall)
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0, 3.0 - room_d / 2, 0.002))
    fl = bpy.context.active_object
    fl.name, fl.scale = "floor", (room_w, room_d, 1)
    fl.data.materials.append(floor)

    x = -total / 2
    centers = []
    for n, (m, a), w in zip(names, mats, widths):
        centers.append(add_painting(n, x + w / 2, m, a, frame))
        x += w + GAP_M
    for i, c in enumerate(centers):
        add_spot(f"spot_{i}", (c.x, c.y - 2.2, 3.2), c)
    ld = bpy.data.lights.new("fill", "AREA"); ld.energy, ld.size = 80, 5
    fill = bpy.data.objects.new("fill", ld); bpy.context.collection.objects.link(fill)
    fill.location = (0, 3.0 - cam_back * 0.5, 3.3)

    cd = bpy.data.cameras.new("camera"); cd.lens = 28
    cam = bpy.data.objects.new("camera", cd); bpy.context.collection.objects.link(cam)
    cam.location, cam.rotation_euler = (0, 3.0 - cam_back, 1.6), (math.pi / 2, 0, 0)

    sc = bpy.context.scene
    sc.camera = cam
    sc.render.engine = "CYCLES"
    sc.cycles.samples, sc.cycles.use_denoising = SAMPLES, True
    sc.render.resolution_x, sc.render.resolution_y = RES_X, RES_Y
    sc.render.image_settings.file_format = "PNG"
    try:
        sc.view_settings.view_transform = "Standard"
    except Exception:
        pass
    world = bpy.data.worlds.new("w") if not bpy.data.worlds else bpy.data.worlds[0]
    sc.world = world
    world.use_nodes = True
    bg = next((n for n in world.node_tree.nodes if n.type == "BACKGROUND"), None)
    if bg:
        bg.inputs[0].default_value = (0.02, 0.02, 0.025, 1)


def main():
     # При запуске из окна Blender собирает сцену для просмотра, в фоновом режиме рендерит before и after
    variant = parse_cli()
    if not bpy.app.background:
        build_scene("after")
        print("Сцена собрана (вариант 'after'). Шейдер: вкладка Shading. Рендер: F12.")
        return
    os.makedirs(OUT_DIR, exist_ok=True)
    for v in (list(VARIANTS) if variant == "all" else [variant]):
        build_scene(v)
        out = os.path.abspath(os.path.join(OUT_DIR, f"gallery_{v}.png"))
        bpy.context.scene.render.filepath = out
        bpy.ops.render.render(write_still=True)
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(os.path.join(OUT_DIR, f"gallery_{v}.blend")))
        print("Сохранено:", out)


if __name__ == "__main__":
    main()
