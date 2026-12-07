"""Run in the RAMMS UE 5.8 editor with -ExecutePythonScript."""

import json
import math
import os
import random
import traceback
from pathlib import Path

import unreal as u

ROOT = Path(__file__).resolve().parent
CONTENT = "/RammsAssets/FoodContainer"
WIDTH, HEIGHT = 640, 400
ACTORS = u.get_editor_subsystem(u.EditorActorSubsystem)
WORLD = u.get_editor_subsystem(u.UnrealEditorSubsystem).get_editor_world()
LIB = u.EditorAssetLibrary
MATERIALS = u.MaterialEditingLibrary
RNG = random.Random(35198)
CUBE = u.load_asset("/Engine/BasicShapes/Cube")
SPHERE = u.load_asset("/Engine/BasicShapes/Sphere")
CYLINDER = u.load_asset("/Engine/BasicShapes/Cylinder")


def material(name, rgb, roughness=0.5, glass=False, texture=None):
    path = f"{CONTENT}/M_{name}"
    asset = LIB.load_asset(path) if LIB.does_asset_exist(path) else None
    if asset:
        return asset
    asset = u.AssetToolsHelpers.get_asset_tools().create_asset(f"M_{name}", CONTENT, u.Material, u.MaterialFactoryNew())
    asset.set_editor_property("two_sided", True)
    if glass:
        asset.set_editor_property("blend_mode", u.BlendMode.BLEND_TRANSLUCENT)
        asset.set_editor_property(
            "translucency_lighting_mode", u.TranslucencyLightingMode.TLM_SURFACE_PER_PIXEL_LIGHTING
        )
    color = MATERIALS.create_material_expression(asset, u.MaterialExpressionConstant3Vector, -300, 0)
    color.set_editor_property("constant", u.LinearColor(*rgb, 1))
    if texture:
        sample = MATERIALS.create_material_expression(asset, u.MaterialExpressionTextureSample, -350, -120)
        sample.set_editor_property("texture", texture)
        MATERIALS.connect_material_property(sample, "RGB", u.MaterialProperty.MP_BASE_COLOR)
    else:
        MATERIALS.connect_material_property(color, "", u.MaterialProperty.MP_BASE_COLOR)
    constants = [(roughness, u.MaterialProperty.MP_ROUGHNESS)]
    if glass:
        constants.append((0.25, u.MaterialProperty.MP_OPACITY))
    for i, (value, prop) in enumerate(constants):
        node = MATERIALS.create_material_expression(asset, u.MaterialExpressionConstant, -300, 100 + 90 * i)
        node.set_editor_property("r", value)
        MATERIALS.connect_material_property(node, "", prop)
    MATERIALS.recompile_material(asset)
    LIB.save_loaded_asset(asset)
    return asset


def import_wood():
    path = f"{CONTENT}/T_ButcherBlock"
    if LIB.does_asset_exist(path):
        return LIB.load_asset(path)
    task = u.AssetImportTask()
    for key, value in dict(
        filename=str(ROOT / "T_ButcherBlock.png"), destination_path=CONTENT, automated=True, save=True
    ).items():
        task.set_editor_property(key, value)
    u.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    return task.get_objects()[0]


def import_mesh(name, surface):
    path = f"{CONTENT}/SM_{name}"
    existing = LIB.load_asset(path) if LIB.does_asset_exist(path) else None
    if existing and existing.get_bounding_box().min.z >= -0.001:
        return existing
    u.SystemLibrary.execute_console_command(WORLD, "Interchange.FeatureFlags.Import.OBJ 0")
    task = u.AssetImportTask()
    options = u.FbxImportUI()
    options.set_editor_property("import_materials", False)
    options.set_editor_property("import_textures", False)
    options.set_editor_property("mesh_type_to_import", u.FBXImportType.FBXIT_STATIC_MESH)
    for key, value in dict(
        filename=str(ROOT / f"{name}.obj"),
        destination_path=CONTENT,
        destination_name=f"SM_{name}",
        automated=True,
        save=False,
        replace_existing=existing is not None,
        replace_existing_settings=True,
        options=options,
    ).items():
        task.set_editor_property(key, value)
    u.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    mesh = task.get_objects()[0]
    mesh.set_material(0, surface)
    LIB.save_loaded_asset(mesh)
    bounds = mesh.get_bounding_box()
    if bounds.min.z < -0.001 or bounds.max.z <= 0:
        raise ValueError(f"{name} imported with invalid upright bounds: {bounds}")
    u.log(f"{name} bounds = {bounds}")
    return mesh


def build_blueprint(meshes):
    name = "BP_FoodContainer"
    path = f"{CONTENT}/{name}"
    if LIB.does_asset_exist(path):
        return
    factory = u.BlueprintFactory()
    factory.set_editor_property("parent_class", u.Actor)
    blueprint = u.AssetToolsHelpers.get_asset_tools().create_asset(name, CONTENT, u.Blueprint, factory)
    subsystem = u.get_engine_subsystem(u.SubobjectDataSubsystem)
    access = u.SubobjectDataBlueprintFunctionLibrary
    root = subsystem.k2_gather_subobject_data_for_blueprint(blueprint)[0]
    for part in ("Jar", "Sleeve", "Brim", "Lid"):
        params = u.AddNewSubobjectParams(
            parent_handle=root, new_class=u.StaticMeshComponent, blueprint_context=blueprint
        )
        handle, error = subsystem.add_new_subobject(params)
        if not access.is_handle_valid(handle):
            raise RuntimeError(f"Could not add {part} to {name}: {error}")
        subsystem.rename_subobject(handle, u.Text(part))
        component = access.get_object(subsystem.k2_find_subobject_data_from_handle(handle))
        component.set_static_mesh(meshes[part])
        component.set_editor_property("relative_location", u.Vector(0.0, 0.0, 8.53 if part == "Lid" else 0.0))
        component.set_collision_enabled(u.CollisionEnabled.NO_COLLISION)
    u.BlueprintEditorLibrary.compile_blueprint(blueprint)
    if not LIB.save_loaded_asset(blueprint):
        raise RuntimeError(f"Could not save {path}")


def actor(kind, xyz, rotation=None):
    a = ACTORS.spawn_actor_from_class(kind, u.Vector(*xyz), rotation or u.Rotator())
    a.tags = ["BrimSynth"]
    return a


def body(mesh, surface, xyz, scale=(1.0, 1.0, 1.0), rotation=None, cls=0):
    a = ACTORS.spawn_actor_from_object(mesh, u.Vector(*xyz), rotation or u.Rotator())
    a.tags = ["BrimSynth"]
    c = a.static_mesh_component
    c.set_mobility(u.ComponentMobility.MOVABLE)
    if surface is not None:
        c.set_material(0, surface)
    a.set_actor_scale3d(u.Vector(*scale))
    return a, c, cls


def rotation(pitch=0.0, yaw=0.0, roll=0.0):
    return u.Rotator(pitch=pitch, yaw=yaw, roll=roll)


def point_camera(eye, aim, roll):
    result = u.MathLibrary.find_look_at_rotation(u.Vector(*eye), u.Vector(*aim))
    result.roll = roll
    return result


def projection():
    plane = u.Plane
    return u.Matrix(
        x_plane=plane(2 * 398.4 / WIDTH, 0, 0, 0),
        y_plane=plane(0, 2 * 398.3 / HEIGHT, 0, 0),
        z_plane=plane(2 * 338 / WIDTH - 1, 1 - 2 * 203.2 / HEIGHT, 0, 1),
        w_plane=plane(0, 0, 0.5, 0),
    )


def capture(component, target, name, source, warmup):
    component.set_editor_property("capture_source", source)
    component.set_editor_property("texture_target", target)
    for _ in range(warmup):
        component.capture_scene()
    u.RenderingLibrary.export_render_target(WORLD, target, str(OUTPUT), name + ".png")


def light(xyz, aim, lumens, size, temperature):
    a = actor(u.RectLight, xyz, point_camera(xyz, aim, 0.0))
    c = a.get_component_by_class(u.RectLightComponent)
    c.set_mobility(u.ComponentMobility.MOVABLE)
    for key, value in dict(
        intensity_units=u.LightUnits.LUMENS,
        intensity=lumens,
        source_width=size,
        source_height=size * 0.7,
        attenuation_radius=550.0,
        use_temperature=True,
        temperature=temperature,
    ).items():
        c.set_editor_property(key, value)
    return a


def frame(index, meshes, surfaces, camera, rgb_target, mask_target):
    r = RNG
    core = index % 2 == 0
    room_match = core and r.random() < 0.55
    az = r.uniform(0, 2 * math.pi)
    if core:
        span = r.uniform(0, 1)
        back, height = 15 + 9 * span, 25 + 15 * span
    else:
        el, dist = math.radians(r.uniform(15, 90)), r.uniform(20, 80)
        back, height = dist * math.cos(el), dist * math.sin(el)
    eye = (back * math.cos(az), back * math.sin(az), height + 5.5)
    jitter = max(4.0, back * 0.45) if core else max(7.0, height * 0.45)
    aim = (r.uniform(-jitter, jitter), r.uniform(-jitter, jitter), r.uniform(4, 12))
    roll = r.uniform(-16, 16)
    raw_turn = r.randrange(4)
    if core and r.random() < 0.75:
        raw_turn = 3
    cam_rotation = point_camera(eye, aim, roll + 90 * raw_turn)
    camera.set_actor_location_and_rotation(u.Vector(*eye), cam_rotation, False, True)
    up, right = camera.get_actor_up_vector().z, camera.get_actor_right_vector().z
    quarter_turn = max(range(4), key=(up, right, -up, -right).__getitem__)
    surface = surfaces
    table = "Wood" if room_match else r.choices(["Wood", "Laminate", "Cloth", "Counter"], [65, 13, 10, 12])[0]
    items = [
        body(CUBE, surface[table], (-22, 9, -1.6), (1.08, 0.8, 0.032)),
        body(CUBE, surface["Floor"], (0, 0, -75), (9, 9, 0.08)),
    ]
    for x in (-69, 25):
        for y in (-25, 43):
            items += [body(CUBE, surface["Wood"], (x, y, -38), (0.055, 0.055, 0.72))]
    items += [
        body(CUBE, surface["Laminate"], (0, 210, 45), (4.3, 0.09, 2.4)),
        body(CUBE, surface["Laminate"], (-208, 0, 45), (0.09, 4.3, 2.4)),
    ]
    if r.random() < 0.7:
        # Cabinets and a chair base around the far edge of the tabletop.
        items += [
            body(CUBE, surface["Wood"], (-100, 45, -30), (0.42, 0.72, 0.9)),
            body(CUBE, surface["Black"], (50, 60, -35), (0.44, 0.48, 0.045)),
            body(CYLINDER, surface["Black"], (50, 60, -54), (0.05, 0.05, 0.4)),
        ]
    color = r.choices(["Blue", "Black"], [92, 8])[0]
    contents = r.choice(["empty", "empty", "Food", "Water"])
    lid = r.choices(["on", "off", "askew"], [48, 43, 9])[0]
    variant = r.choices(["full", "no_brim", "absent"], [90, 5, 5])[0]
    if variant != "absent":
        items += [body(meshes["Jar"], surface["Glass"], (0, 0, 0))]
        if variant == "full":
            items += [
                body(meshes["Brim"], surface[color], (0, 0, 0), cls=1),
                body(meshes["Sleeve"], surface[color], (0, 0, 0)),
            ]
        if lid != "off":
            offset = (1.4, -0.9, 9.0) if lid == "askew" else (0, 0, 8.53)
            angle = rotation(12, 30, 0) if lid == "askew" else None
            items += [body(meshes["Lid"], surface["Pink"], offset, rotation=angle, cls=2)]
        if contents != "empty":
            level = r.uniform(1.5, 5.0)
            items += [body(CYLINDER, surface[contents], (0, 0, level / 2 + 0.38), (0.093, 0.093, level / 100))]
    clutter = r.choice([0, 4, 9, 16, 23])
    spawned_clutter = 0
    palette = ["Pink", "Blue", "Black", "Wood", "Cloth", "Counter", "Food", "Water"]
    for _ in range(clutter):
        x, y = r.uniform(-69, 29), r.uniform(-28, 46)
        if math.hypot(x, y) < 9:
            continue
        spawned_clutter += 1
        kind = r.randrange(6)
        radius = r.uniform(2.2, 8.0)
        thickness = r.uniform(0.65, 2.0)
        if kind == 0:  # coaster / spare lid
            items += [body(meshes["Lid"], surface[r.choice(palette)], (x, y, 0))]
        elif kind == 1:  # tape / ring
            items += [body(meshes["Brim"], surface[r.choice(palette)], (x, y, -5.1))]
        elif kind == 2:  # cup / upright bottle
            items += [
                body(CYLINDER, surface[r.choice(palette)], (x, y, radius), (radius / 50, radius / 50, radius / 50))
            ]
        elif kind == 3 and any(meshes["props"]):
            prop = r.choice([value for value in meshes["props"] if value is not None])
            bounds = prop.get_bounding_box()
            factor = 2 * radius / max(bounds.max.x - bounds.min.x, bounds.max.y - bounds.min.y, 1)
            if factor > 0 and factor < 20:
                items += [
                    body(
                        prop,
                        None,
                        (x, y, -bounds.min.z * factor),
                        (factor,) * 3,
                        rotation=rotation(yaw=r.uniform(0, 360)),
                    )
                ]
        else:  # laptop / boxes / napkins
            items += [
                body(
                    CUBE,
                    surface[r.choice(palette)],
                    (x, y, thickness),
                    (radius / 28, radius / 42, thickness / 50),
                    rotation=rotation(yaw=r.uniform(0, 360)),
                )
            ]
    if room_match:
        items += [
            body(CYLINDER, surface["Counter"], (-19, 21, 11), (0.055, 0.055, 0.22)),
            body(CUBE, surface["Black"], (12, -23, 0.45), (0.26, 0.18, 0.009)),
            body(CUBE, surface["Laminate"], (13, -30, 8), (0.26, 0.011, 0.15), rotation=rotation(roll=20)),
        ]
    if clutter >= 9:
        x, y = r.choice([-85, 54]), r.choice([-58, 65])
        items += [
            body(SPHERE, surface["Cloth"], (x, y, 35), (0.43, 0.28, 0.78)),
            body(SPHERE, surface["Skin"], (x, y, 85), (0.22, 0.19, 0.26)),
        ]
        if r.random() < 0.55:
            x = r.uniform(-17, 17)
            items += [
                body(SPHERE, surface["Skin"], (x, -5, 9), (0.12, 0.25, 0.066)),
                body(SPHERE, surface["Cloth"], (x, -22, 10), (0.14, 0.30, 0.105)),
            ]
    if r.random() < 0.85:
        for offset in (-1.3, 1.3):
            v = (
                camera.get_actor_location()
                + camera.get_actor_forward_vector() * 10
                + camera.get_actor_right_vector() * offset
                - camera.get_actor_up_vector() * 5.1
            )
            items += [body(CUBE, surface["Black"], (v.x, v.y, v.z), (0.032, 0.009, 0.018), rotation=cam_rotation)]
    lighting = (
        "overhead"
        if room_match
        else r.choices(["overhead", "daylight", "warm", "spot", "mixed"], [44, 16, 12, 13, 15])[0]
    )
    temperature = {"overhead": 4800, "daylight": 6500, "warm": 2700, "spot": 3950, "mixed": 3200}[lighting]
    temperature = min(6500, max(2700, temperature + r.uniform(-350, 350)))
    brightness = "normal" if room_match else r.choice(["dim", "normal", "normal", "normal", "bright"])
    exposure = {"dim": -7.5, "normal": -5.7, "bright": -3.8}[brightness] + r.uniform(-0.35, 0.35)
    if room_match:
        exposure += 0.7
    xyz = (r.uniform(-45, 45), r.uniform(-45, 45), r.uniform(90, 150))
    if lighting == "daylight":
        xyz = (r.choice([-110, 110]), r.uniform(-45, 45), 65)
    if lighting == "spot":
        xyz = (r.uniform(-100, 100), r.uniform(-100, 100), 42)
    lights = [light(xyz, (0, 0, 5), r.uniform(750, 1700), 4 if lighting == "spot" else 45, temperature)]
    if lighting in ("mixed", "overhead"):
        lights += [light((45, -49, 120), (0, 0, 5), r.uniform(250, 700), 55, 6100)]
    if room_match or r.random() < 0.7:
        lights += [light((-95, 125, 150), (0, 0, -48), 930, 110, 5100)]
    component = camera.get_component_by_class(u.SceneCaptureComponent2D)
    post = u.PostProcessSettings()
    for key, value in dict(
        auto_exposure_method=u.AutoExposureMethod.AEM_MANUAL,
        auto_exposure_apply_physical_camera_exposure=False,
        auto_exposure_bias=exposure,
        motion_blur_amount=0.0,
    ).items():
        post.set_editor_property(f"override_{key}", True)
        post.set_editor_property(key, value)
    component.set_editor_property("post_process_settings", post)
    stem = f"{index:06d}"
    capture(component, rgb_target, stem + "_rgb", u.SceneCaptureSource.SCS_FINAL_COLOR_LDR, 4)
    for _, comp, cls in items:
        for slot in range(comp.get_num_materials()):
            comp.set_material(slot, surface[["MaskBlack", "MaskRed", "MaskGreen"][cls]])
    capture(component, mask_target, stem + "_mask", u.SceneCaptureSource.SCS_BASE_COLOR, 1)
    for a in lights + [item[0] for item in items]:
        ACTORS.destroy_actor(a)
    return dict(
        index=index,
        core=core,
        room_match=room_match,
        elevation=math.degrees(math.atan2(height, back)),
        distance=math.hypot(height, back) / 100,
        clutter=spawned_clutter,
        clutter_target=clutter,
        table=table,
        lighting=lighting,
        temperature=temperature,
        brightness=brightness,
        exposure=exposure,
        color=color,
        contents=contents,
        lid=lid,
        variant=variant,
        quarter_turn=quarter_turn,
    )


def main():
    global OUTPUT
    OUTPUT = ROOT / os.getenv("BRIM_OUTPUT", "samples")
    OUTPUT.mkdir(exist_ok=True)
    surfaces = {}
    for key, rgb, rough in (
        ("Glass", (0.69, 0.75, 0.79), 0.12),
        ("Blue", (0.008, 0.24, 0.53), 0.58),
        ("Black", (0.009, 0.011, 0.015), 0.65),
        ("Pink", (0.81, 0.59, 0.65), 0.29),
        ("Food", (0.32, 0.10, 0.034), 0.61),
        ("Water", (0.22, 0.36, 0.24), 0.25),
        ("Wood", (0.68, 0.55, 0.38), 0.63),
        ("Laminate", (0.48, 0.48, 0.44), 0.49),
        ("Cloth", (0.17, 0.14, 0.12), 0.83),
        ("Counter", (0.60, 0.61, 0.59), 0.42),
        ("Floor", (0.15, 0.11, 0.075), 0.53),
        ("Skin", (0.48, 0.27, 0.17), 0.64),
        ("MaskBlack", (0, 0, 0), 0.7),
        ("MaskRed", (1, 0, 0), 0.7),
        ("MaskGreen", (0, 1, 0), 0.7),
    ):
        surfaces[key] = material(key, rgb, rough, key == "Glass")
    surfaces["Wood"] = material("WoodGrain", (0.68, 0.55, 0.38), 0.63, texture=import_wood())
    meshes = {
        name: import_mesh(name, surfaces[key])
        for name, key in (("Jar", "Glass"), ("Brim", "Blue"), ("Sleeve", "Blue"), ("Lid", "Pink"))
    }
    prop_folder = "/RammsAssets/Furniture/DojoParts/Meshes"
    meshes["props"] = []
    for suffix in ("Bowl", "Coffee_maker_cup", "Coffee_maker_cup_01"):
        key = "electronics_kitchen__" + suffix
        path = f"{prop_folder}/{key}/{key}__root"
        if LIB.does_asset_exist(path):
            meshes["props"].append(LIB.load_asset(path))
    u.AutomationUtilsBlueprintLibrary.finish_all_asset_compilation()
    build_blueprint(meshes)
    if os.getenv("BRIM_ASSET_ONLY"):
        blueprint_class = LIB.load_blueprint_class(f"{CONTENT}/BP_FoodContainer")
        assembled = actor(blueprint_class, (0, 0, 0))
        try:
            components = {
                part.static_mesh.get_name(): part for part in assembled.get_components_by_class(u.StaticMeshComponent)
            }
            if sorted(components) != ["SM_Brim", "SM_Jar", "SM_Lid", "SM_Sleeve"]:
                raise ValueError(f"Unexpected food-container components: {sorted(components)}")
            lid_part = components["SM_Lid"]
            if not math.isclose(lid_part.get_world_location().z, 8.53, abs_tol=0.001):
                raise ValueError("Food-container lid has the wrong seated height")
            for key in ("SM_Brim", "SM_Sleeve"):
                components[key].set_material(0, surfaces["Black"])
            lid_part.set_visibility(False)
            (OUTPUT / "asset-check.json").write_text(
                json.dumps(
                    {
                        "parts": sorted(components),
                        "lid_seated_z_cm": lid_part.get_world_location().z,
                        "lid_hidden": not lid_part.is_visible(),
                        "brim_material": components["SM_Brim"].get_material(0).get_name(),
                        "sleeve_material": components["SM_Sleeve"].get_material(0).get_name(),
                    },
                    indent=2,
                )
            )
        finally:
            ACTORS.destroy_actor(assembled)
        return
    camera = actor(u.SceneCapture2D, (0, 0, 0))
    comp = camera.get_component_by_class(u.SceneCaptureComponent2D)
    for key, value in dict(
        capture_every_frame=False,
        capture_on_movement=False,
        always_persist_rendering_state=True,
        use_custom_projection_matrix=True,
        custom_projection_matrix=projection(),
        post_process_blend_weight=1.0,
    ).items():
        comp.set_editor_property(key, value)
    targets = [
        u.RenderingLibrary.create_render_target2d(WORLD, WIDTH, HEIGHT, u.TextureRenderTargetFormat.RTF_RGBA8)
        for _ in range(2)
    ]
    start, count = int(os.getenv("BRIM_START", "0")), int(os.getenv("BRIM_COUNT", "30"))
    with (OUTPUT / "manifest.jsonl").open("w") as out:
        for index in range(start, start + count):
            if index == start:
                RNG.seed(35198 + start)
            print(json.dumps(frame(index, meshes, surfaces, camera, *targets)), file=out, flush=True)
    ACTORS.destroy_actor(camera)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        (ROOT / "error.txt").write_text(traceback.format_exc())
        raise
    finally:
        u.SystemLibrary.quit_editor()
