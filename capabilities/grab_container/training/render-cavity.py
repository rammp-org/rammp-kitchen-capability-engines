"""Capture depth-tested wrist views inside the RAMMS Dojo appliances."""

import json
import math
import random
import runpy
from pathlib import Path

import unreal as u

ROOT = Path(__file__).resolve().parent
base = runpy.run_path(str(ROOT / "job.py"))["main"]
B = base.__globals__
ACTORS = B["ACTORS"]
WORLD = B["WORLD"]
BODY, ACTOR, ROT, LOOK, LIGHT, CAPTURE = (
    B[key] for key in ("body", "actor", "rotation", "point_camera", "light", "capture")
)
CUBE, CYLINDER = B["CUBE"], B["CYLINDER"]
CONFIG = json.loads((ROOT / "cavity-layout.json").read_text())
APPLIANCES = {}
SLOT_CACHE = {}
DRESS = {}


def dressing():
    if DRESS:
        return DRESS
    content = B["CONTENT"]
    lib = B["LIB"]
    for key in ("Tile", "Vent", "Warning"):
        name = "T_Cavity" + key
        path = f"{content}/{name}"
        if lib.does_asset_exist(path):
            texture = lib.load_asset(path)
        else:
            task = u.AssetImportTask()
            task.filename = str(ROOT / (name + ".png"))
            task.destination_path = content
            task.automated = True
            task.save = True
            u.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
            texture = task.get_objects()[0]
        DRESS[key] = B["material"]("Cavity" + key, (0.7, 0.7, 0.68), 0.60, texture=texture)
    DRESS["Enamel"] = B["material"]("CavityEnamel", (0.78, 0.78, 0.72), 0.25)
    u.AutomationUtilsBlueprintLibrary.finish_all_asset_compilation()
    return DRESS


def appliance_assets(config):
    name = config["asset"]
    if name not in APPLIANCES:
        directory = f"/RammsAssets/Furniture/DojoParts/Meshes/{name}"
        APPLIANCES[name] = {part: u.load_asset(f"{directory}/{name}__{part}") for part in ["root", *config["doors"]]}
        u.AutomationUtilsBlueprintLibrary.finish_all_asset_compilation()
    return APPLIANCES[name]


def appliance(config, angle):
    assets = appliance_assets(config)
    parts = [BODY(assets["root"], None, config.get("origin", [0, 0, 0]), rotation=ROT(yaw=config["yaw"]))]
    for name, spec in config["doors"].items():
        hinge, sign = spec
        parts.append(BODY(assets[name], None, hinge, rotation=ROT(yaw=config["yaw"] + angle * sign)))
    return parts


def transparent_slots(mesh):
    name = mesh.get_path_name()
    if name not in SLOT_CACHE:
        slots = mesh.get_editor_property("static_materials")
        SLOT_CACHE[name] = [
            i
            for i, slot in enumerate(slots)
            if "glass" in str(slot.get_editor_property("material_slot_name")).lower()
            and slot.get_editor_property("material_interface").get_base_material().get_editor_property("blend_mode")
            in (u.BlendMode.BLEND_TRANSLUCENT, u.BlendMode.BLEND_ADDITIVE)
        ]
    return SLOT_CACHE[name]


def frame(index, meshes, surfaces, camera, rgb_target, mask_target):
    rng = random.Random(128431 + index)
    scene = "microwave" if index % 2 == 0 else "fridge"
    cfg = CONFIG[scene]
    room_match = scene == "microwave" and rng.random() < 0.60
    shelf_no = rng.randrange(len(cfg["shelves"]))
    z = cfg["shelves"][shelf_no]
    front = cfg["front"]
    lateral = cfg["center_y"]
    depth = rng.uniform(*cfg["depth"])
    x = front + depth
    y = lateral + rng.uniform(-cfg["shift"], cfg["shift"])
    target_z = z + 5.5
    variant = rng.choices(["full", "no_brim", "absent"], [91, 4, 5])[0]
    lid = (
        rng.choices(["on", "off", "askew"], [58, 33, 9])[0]
        if scene == "microwave"
        else rng.choices(["on", "off", "askew"], [48, 43, 9])[0]
    )
    color = rng.choices(["Blue", "Black"], [88, 12])[0]
    contents = rng.choices(["empty", "food", "water"], [55, 32, 13])[0]
    angle = rng.uniform(50, 82) if rng.random() < 0.34 else rng.uniform(85, 117)
    if room_match and rng.random() < 0.8:
        angle = rng.uniform(82, 110)
    built = appliance(cfg, angle)
    items = [*built]
    if scene == "microwave":
        dress = dressing()
        if room_match or rng.random() < 0.53:
            built[0][1].set_material(3, dress["Enamel"])
        items.extend(
            (
                BODY(CUBE, dress["Tile"], (24, lateral, 47), (0.006, 2.0, 1.0)),
                BODY(CUBE, dress["Warning"], (-16.49, lateral, 28.50), (0.001, 0.31, 0.021)),
                BODY(CUBE, dress["Vent"], (-0.7, lateral + 17.2, 17), (0.135, 0.001, 0.100)),
                BODY(CUBE, dress["Vent"], (-0.6, lateral - 17.9, 17), (0.129, 0.001, 0.093)),
            )
        )
    if variant != "absent":
        items.append(BODY(meshes["Jar"], surfaces["Glass"], (x, y, z)))
        if variant == "full":
            items.extend(
                (
                    BODY(meshes["Sleeve"], surfaces[color], (x, y, z)),
                    BODY(meshes["Brim"], surfaces[color], (x, y, z), cls=1),
                )
            )
        if lid != "off":
            offset = (x + 1.2, y - 0.8, z + 9.0) if lid == "askew" else (x, y, z + 8.53)
            items.append(
                BODY(
                    meshes["Lid"],
                    surfaces["Pink"],
                    offset,
                    rotation=ROT(pitch=11, yaw=25) if lid == "askew" else None,
                    cls=2,
                )
            )
        if contents != "empty":
            level = rng.uniform(1.2, 4.8)
            items.append(
                BODY(
                    CYLINDER, surfaces[contents.capitalize()], (x, y, z + 0.38 + level / 2), (0.092, 0.092, level / 100)
                )
            )
    clutter = rng.randint(0, 5) if scene == "fridge" else rng.randint(0, 2)
    for _ in range(clutter):
        qx = front + rng.uniform(*cfg["depth"])
        qy = lateral + rng.uniform(-cfg["clutter_width"], cfg["clutter_width"])
        qz = rng.choice(cfg["shelves"])
        if qz == z and variant != "absent" and math.hypot(qx - x, qy - y) < 12:
            continue
        surface = surfaces[rng.choice(["Pink", "Blue", "Counter", "Food", "Water", "Laminate"])]
        kind = rng.randrange(4)
        if kind == 0:
            items.append(BODY(meshes["Lid"], surface, (qx, qy, qz), (0.7, 0.7, 0.5)))
        elif kind == 1:
            items.append(BODY(meshes["Brim"], surface, (qx, qy, qz - 3.06), (0.6, 0.6, 0.6)))
        elif kind == 2:
            height = rng.uniform(4, 14) if scene == "fridge" else rng.uniform(1, 4)
            radius = rng.uniform(2, 4.8)
            items.append(BODY(CYLINDER, surface, (qx, qy, qz + height * 0.5), (radius / 50, radius / 50, height / 100)))
        elif meshes["props"]:
            prop = rng.choice(meshes["props"])
            bounds = prop.get_bounding_box()
            scale = 7 / max(bounds.max.x - bounds.min.x, bounds.max.y - bounds.min.y, 1)
            items.append(BODY(prop, None, (qx, qy, qz - bounds.min.z * scale), (scale,) * 3))
    if scene == "microwave":
        items.append(BODY(CUBE, surfaces["Wood"], (front + 13, lateral, cfg["counter_top"] - 2), (0.62, 1.1, 0.04)))
    if scene == "fridge" and rng.random() < 0.19:
        low, high = -12, 7
    elif rng.random() < 0.12:
        low, high = 33, 54
    else:
        low, high = rng.choice([(5, 15), (15, 30), (15, 30), (30, 45)])
    if room_match and rng.random() < 0.75:
        low, high = 9, 31
    elevation = rng.uniform(low, high)
    azimuth = rng.uniform(-35, 35)
    a = math.radians(azimuth)
    limit = math.degrees(math.acos(min(1.0, (depth + 1.2) / (60 * math.cos(a)))))
    elevation = min(elevation, max(0.0, limit - 0.25))
    e = math.radians(elevation)
    minimum = max(20, (depth + 1.2) / (math.cos(e) * math.cos(a)))
    if room_match:
        minimum = max(29, minimum)
    distance = rng.uniform(minimum, 60)
    eye = (
        x - distance * math.cos(e) * math.cos(a),
        y + distance * math.cos(e) * math.sin(a),
        target_z + distance * math.sin(e),
    )
    jitter = 1.0 if rng.random() < 0.7 else rng.uniform(3, 10)
    aim = (x, y + rng.uniform(-jitter, jitter), target_z + rng.uniform(-jitter, jitter))
    roll = rng.uniform(-12, 12) + (0 if room_match else 90 * rng.choices([0, 1, 2, 3], [65, 12, 10, 13])[0])
    camera_rotation = LOOK(eye, aim, roll)
    camera.set_actor_location_and_rotation(u.Vector(*eye), camera_rotation, False, True)
    up, right = camera.get_actor_up_vector().z, camera.get_actor_right_vector().z
    turn = max(range(4), key=(up, right, -up, -right).__getitem__)
    if rng.random() < 0.77:
        for offset in (-1.3, 1.3):
            v = (
                camera.get_actor_location()
                + camera.get_actor_forward_vector() * 10
                + camera.get_actor_right_vector() * offset
                - camera.get_actor_up_vector() * 5.1
            )
            items.append(
                BODY(CUBE, surfaces["Black"], (v.x, v.y, v.z), (0.032, 0.009, 0.018), rotation=camera_rotation)
            )
    lamp = rng.random() < (0.72 if scene == "fridge" else 0.30 if room_match else 0.62)
    temperature = rng.uniform(4900, 6600) if scene == "fridge" else rng.uniform(2900, 5200)
    exterior = rng.uniform(2700, 6200)
    lighting = [
        LIGHT(
            (front - 38, lateral + rng.uniform(-24, 24), target_z + rng.uniform(20, 50)),
            (x, y, target_z),
            rng.uniform(100, 550),
            rng.uniform(22, 42),
            exterior,
        )
    ]
    if lamp:
        lighting.append(
            LIGHT(
                (front + cfg["light_depth"], lateral + cfg["light_y"], z + cfg["light_height"]),
                (x, y, target_z),
                rng.uniform(*cfg["lamp"]),
                rng.uniform(3, 8),
                temperature,
            )
        )
    comp = camera.get_component_by_class(u.SceneCaptureComponent2D)
    post = u.PostProcessSettings()
    exposure = rng.uniform(-5.8, -3.7) if lamp else rng.uniform(-5.5, -3.4)
    for key, value in dict(
        auto_exposure_method=u.AutoExposureMethod.AEM_MANUAL,
        auto_exposure_apply_physical_camera_exposure=False,
        auto_exposure_bias=exposure,
        motion_blur_amount=0.0,
    ).items():
        post.set_editor_property(f"override_{key}", True)
        post.set_editor_property(key, value)
    comp.set_editor_property("post_process_settings", post)
    name = f"{index:06d}"
    CAPTURE(comp, rgb_target, name + "_rgb", u.SceneCaptureSource.SCS_FINAL_COLOR_LDR, 4)
    for a, component, cls in items:
        transparent = transparent_slots(component.static_mesh) if (a, component, cls) in built else []
        for slot in range(component.get_num_materials()):
            if slot not in transparent:
                component.set_material(slot, surfaces[["MaskBlack", "MaskRed", "MaskGreen"][cls]])
    CAPTURE(comp, mask_target, name + "_mask", u.SceneCaptureSource.SCS_BASE_COLOR, 1)
    for actor in lighting + [item[0] for item in items]:
        ACTORS.destroy_actor(actor)
    return dict(
        index=index,
        scene=scene,
        asset=cfg["asset"],
        shelf=shelf_no,
        depth_cm=depth,
        door_angle=angle,
        elevation=elevation,
        azimuth=azimuth,
        distance=distance / 100,
        brightness="normal" if lamp else "dim",
        temperature=temperature if lamp else exterior,
        quarter_turn=turn,
        lid=lid,
        color=color,
        contents=contents,
        variant=variant,
        clutter=clutter,
        lamp=lamp,
        room_match=room_match,
        eye=eye,
        target=(x, y, target_z),
    )


def main():
    B["frame"] = frame
    base()
