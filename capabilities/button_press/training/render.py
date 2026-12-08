"""Wrist-camera views of the Comfee microwave's front, with the five button centres.

Runs in the RAMMS UE 5.8 editor (launch-render.sh stages this file as job.py and editor-jobs.py
runs its main()). One frame is a colour picture and a class picture (each dome its own flat
colour, everything else black); manifest.jsonl carries the camera and the button centres'
pixels, projected with the same pinhole the capture uses.

World (cm): the panel face is the plane x = 0, the camera looks along +x, y is the panel's
right and z is up. The origin is the DEFROST button's centre on the panel.
"""

import json
import math
import os
import random
import time
import traceback
from pathlib import Path

import unreal as u

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
CONTENT = "/Game/ButtonSynth" + os.getenv("BTN_REV", "1")  # in memory only: nothing is saved
WIDTH, HEIGHT = 640, 400
FX, FY, CX, CY = 398.4, 398.3, 338.0, 203.2  # the gen_1_5 wrist camera, pixel centres at integers
ACTORS = u.get_editor_subsystem(u.EditorActorSubsystem)
WORLD = u.get_editor_subsystem(u.UnrealEditorSubsystem).get_editor_world()
LIB = u.EditorAssetLibrary
MAT = u.MaterialEditingLibrary
TOOLS = u.AssetToolsHelpers.get_asset_tools()
CUBE = u.load_asset("/Engine/BasicShapes/Cube")
SPHERE = u.load_asset("/Engine/BasicShapes/Sphere")
BLANK = u.load_asset("/Engine/EngineResources/DefaultTexture")
TAG = "ButtonSynth"
PARK = -100000.0  # cm
SEED = 81250
FACES = json.loads((ASSETS / "faces.json").read_text())
FACE = [v / 10 for v in FACES["face"]]  # left, top, right, bottom in cm (x right, y down)
DOMES = ("DomeCap", "DomeHalf", "DomeFlat", "DomeCone", "DomeBull")
PARTS = (*DOMES, "Disc", "KnobBezel", "KnobCap", "DisplayBezel", "HandleEnd", "HandleGrip")
MASKS = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (0, 1, 1)]  # background, then the five buttons
APPLIANCES = ("microwave", "microwave_2", "microwave_3", "microwave_4", "microwave_5", "minifridge", "fridge")
# (range cm, DEFROST's pixel offset from the image centre) of the real looks at 24, 27, 32.5 and 35 cm
MATCH = (
    [(23.8, 108, 125), (26.8, 96, 112), (32.3, 63, 101), (35.3, 57, 94)] if os.getenv("BTN_MATCH", "0") == "1" else None
)
# The pitched-down press pose (2026-12-08): block frames from 15-55 deg above the panel's normal, 20-38 cm
STEEP = os.getenv("BTN_STEEP", "0") == "1"
AXIS_OUT = u.Rotator(pitch=90.0, yaw=0.0, roll=0.0)  # a lathed part's +z axis pointing out of the panel (-x)


def node(material, kind, x, y, **props):
    expr = MAT.create_material_expression(material, kind, x, y)
    for key, value in props.items():
        expr.set_editor_property(key, value)
    return expr


def wire(source, output, target, name):
    if not MAT.connect_material_expressions(source, output, target, name):
        raise RuntimeError(f"no input {name!r} on {target.get_name()}")


def new_material(name, **props):
    asset = TOOLS.create_asset(name, CONTENT, u.Material, u.MaterialFactoryNew())
    asset.set_editor_property("two_sided", True)
    for key, value in props.items():
        asset.set_editor_property(key, value)
    return asset


def flat_parent():
    """Plain surface: Color, Roughness, Metallic."""
    m = new_material("M_Flat")
    color = node(m, u.MaterialExpressionVectorParameter, -300, 0, parameter_name="Color")
    MAT.connect_material_property(color, "", u.MaterialProperty.MP_BASE_COLOR)
    for i, (key, prop) in enumerate(
        (("Roughness", u.MaterialProperty.MP_ROUGHNESS), ("Metallic", u.MaterialProperty.MP_METALLIC))
    ):
        value = node(m, u.MaterialExpressionScalarParameter, -300, 200 + 100 * i, parameter_name=key, default_value=0.5)
        MAT.connect_material_property(value, "", prop)
    MAT.recompile_material(m)
    return m


def mapped_parent(name, face):
    """Textured surface. The face's picture is laid on by world position (y right, z up), so its
    print cannot come out mirrored; surroundings tile the picture by their own UVs."""
    m = new_material(name)
    sample = node(m, u.MaterialExpressionTextureSampleParameter2D, -300, 0, parameter_name="Tex", texture=BLANK)
    if face:
        where = node(m, u.MaterialExpressionWorldPosition, -900, 0)
        yz = node(m, u.MaterialExpressionComponentMask, -750, 0, r=False, g=True, b=True, a=False)
        wire(where, "", yz, "")
        origin = node(m, u.MaterialExpressionConstant2Vector, -750, 150, r=FACE[0], g=-FACE[1])
        moved = node(m, u.MaterialExpressionSubtract, -600, 0)
        wire(yz, "", moved, "A")
        wire(origin, "", moved, "B")
        size = node(
            m, u.MaterialExpressionConstant2Vector, -600, 150, r=1 / (FACE[2] - FACE[0]), g=-1 / (FACE[3] - FACE[1])
        )
        uv = node(m, u.MaterialExpressionMultiply, -450, 0)
        wire(moved, "", uv, "A")
        wire(size, "", uv, "B")
    else:
        coords = node(m, u.MaterialExpressionTextureCoordinate, -750, 0)
        tile = node(m, u.MaterialExpressionScalarParameter, -750, 150, parameter_name="Tile", default_value=1.0)
        uv = node(m, u.MaterialExpressionMultiply, -450, 0)
        wire(coords, "", uv, "A")
        wire(tile, "", uv, "B")
    wire(uv, "", sample, "UVs")
    tint = node(m, u.MaterialExpressionVectorParameter, -300, 250, parameter_name="Tint")
    out = node(m, u.MaterialExpressionMultiply, -100, 0)
    wire(sample, "RGB", out, "A")
    wire(tint, "", out, "B")
    MAT.connect_material_property(out, "", u.MaterialProperty.MP_BASE_COLOR)
    rough = node(m, u.MaterialExpressionScalarParameter, -300, 450, parameter_name="Roughness", default_value=0.5)
    MAT.connect_material_property(rough, "", u.MaterialProperty.MP_ROUGHNESS)
    MAT.recompile_material(m)
    return m


def chrome_parent():
    """A mirror, unlit: each pixel shows the room picture (Env, lat-long, z up) along its
    reflection vector, and where the reflection points back at the camera, the dark gripper.

    Lumen's reflections of the scene are too coarse for a 12 mm dome, and what a dome shows is
    mostly what stands behind the camera, which the scene does not hold."""
    m = new_material("M_Chrome", shading_model=u.MaterialShadingModel.MSM_UNLIT)
    refl = node(m, u.MaterialExpressionReflectionVectorWS, -1500, 0)
    parts = {}
    for i, key in enumerate("rgb"):
        parts[key] = node(
            m, u.MaterialExpressionComponentMask, -1300, 150 * i, r=key == "r", g=key == "g", b=key == "b", a=False
        )
        wire(refl, "", parts[key], "")
    turn = node(m, u.MaterialExpressionArctangent2, -1100, 0)
    wire(parts["g"], "", turn, "Y")
    wire(parts["r"], "", turn, "X")
    turn_uv = node(m, u.MaterialExpressionMultiply, -950, 0, const_b=1 / (2 * math.pi))
    wire(turn, "", turn_uv, "A")
    spin = node(m, u.MaterialExpressionScalarParameter, -950, 120, parameter_name="Spin", default_value=0.0)
    across = node(m, u.MaterialExpressionAdd, -800, 0)
    wire(turn_uv, "", across, "A")
    wire(spin, "", across, "B")
    polar = node(m, u.MaterialExpressionArccosine, -1100, 300)
    wire(parts["b"], "", polar, "")
    down = node(m, u.MaterialExpressionMultiply, -950, 300, const_b=1 / math.pi)
    wire(polar, "", down, "A")
    uv = node(m, u.MaterialExpressionAppendVector, -650, 100)
    wire(across, "", uv, "A")
    wire(down, "", uv, "B")
    fixed = dict(
        texture=BLANK, mip_value_mode=u.TextureMipValueMode.TMVM_MIP_LEVEL, const_mip_value=0
    )  # no seam where the angle wraps
    env = node(m, u.MaterialExpressionTextureSampleParameter2D, -450, 0, parameter_name="Env", **fixed)
    wire(uv, "", env, "UVs")
    noise = node(m, u.MaterialExpressionTextureSampleParameter2D, -450, 300, parameter_name="Noise", **fixed)
    wire(uv, "", noise, "UVs")
    gain = node(m, u.MaterialExpressionScalarParameter, -450, 220, parameter_name="Gain", default_value=1.0)
    lit = node(m, u.MaterialExpressionMultiply, -250, 0)
    wire(env, "RGB", lit, "A")
    wire(gain, "", lit, "B")
    # The gripper: where reflection . camera direction is above BlobCos, with a ragged edge.
    back = node(m, u.MaterialExpressionDotProduct, -1100, 600)
    wire(refl, "", back, "A")
    wire(node(m, u.MaterialExpressionCameraVectorWS, -1300, 700), "", back, "B")
    ragged = node(m, u.MaterialExpressionMultiply, -250, 400)
    wire(noise, "R", ragged, "A")
    wire(
        node(m, u.MaterialExpressionScalarParameter, -450, 520, parameter_name="BlobNoise", default_value=0.2),
        "",
        ragged,
        "B",
    )
    plus = node(m, u.MaterialExpressionAdd, -100, 500)
    wire(back, "", plus, "A")
    wire(ragged, "", plus, "B")
    over = node(m, u.MaterialExpressionSubtract, 50, 500)
    wire(plus, "", over, "A")
    wire(
        node(m, u.MaterialExpressionScalarParameter, -100, 650, parameter_name="BlobCos", default_value=0.9),
        "",
        over,
        "B",
    )
    sharp = node(m, u.MaterialExpressionMultiply, 200, 500, const_b=30.0)
    wire(over, "", sharp, "A")
    mask = node(m, u.MaterialExpressionSaturate, 350, 500)
    wire(sharp, "", mask, "")
    blob = node(m, u.MaterialExpressionVectorParameter, 200, 300, parameter_name="Blob")
    mix = node(m, u.MaterialExpressionLinearInterpolate, 500, 100)
    wire(lit, "", mix, "A")
    wire(blob, "", mix, "B")
    wire(mask, "", mix, "Alpha")
    MAT.connect_material_property(mix, "", u.MaterialProperty.MP_EMISSIVE_COLOR)
    MAT.recompile_material(m)
    return m


def instance(parent, **params):
    """A dynamic instance: its parameters change every frame, which on an instance asset costs a
    material update over every component in the level (1 s a frame and growing, 2026-12-08)."""
    return tune(u.MaterialLibrary.create_dynamic_material_instance(WORLD, parent), **params)


def tune(inst, **params):
    for key, value in params.items():
        if isinstance(value, int | float):
            inst.set_scalar_parameter_value(key, float(value))
        elif isinstance(value, tuple):
            inst.set_vector_parameter_value(key, u.LinearColor(*value, 1.0))
        else:
            inst.set_texture_parameter_value(key, value)
    return inst


def import_file(path, name, **options):
    task = u.AssetImportTask()
    for key, value in dict(
        filename=str(path),
        destination_path=CONTENT,
        destination_name=name,
        automated=True,
        save=False,
        replace_existing=True,
        **options,
    ).items():
        task.set_editor_property(key, value)
    TOOLS.import_asset_tasks([task])
    asset = task.get_objects()[0]
    if isinstance(asset, u.Texture2D):
        asset.set_editor_property("never_stream", True)  # a capture must not see a half-loaded mip
    return asset


def import_mesh(name):
    u.SystemLibrary.execute_console_command(WORLD, "Interchange.FeatureFlags.Import.OBJ 0")
    options = u.FbxImportUI()
    options.set_editor_property("import_materials", False)
    options.set_editor_property("import_textures", False)
    options.set_editor_property("mesh_type_to_import", u.FBXImportType.FBXIT_STATIC_MESH)
    return import_file(ASSETS / f"{name}.obj", f"SM_{name}", options=options)


def shared():
    """Everything made once per editor session: parents, instances, meshes, textures."""
    s = dict(
        flat=flat_parent(),
        face=mapped_parent("M_Face", True),
        tiled=mapped_parent("M_Tiled", False),
        chrome=chrome_parent(),
    )
    s["mesh"] = {name: import_mesh(name) for name in PARTS}
    s["faces"] = [import_file(ASSETS / f"T_Face{i}.png", f"T_Face{i}") for i in range(len(FACES["faces"]))]
    s["envs"] = [import_file(ASSETS / f"T_Env{i}.png", f"T_Env{i}") for i in range(24)]
    s["noise"] = import_file(ASSETS / "T_Noise.png", "T_Noise")
    s["tiles"] = [import_file(ASSETS / f"T_Tile{i}.png", f"T_Tile{i}") for i in range(4)]
    s["woods"] = [import_file(ASSETS / f"T_Wood{i}.png", f"T_Wood{i}") for i in range(4)]
    u.AutomationUtilsBlueprintLibrary.finish_all_asset_compilation()
    s["mask"] = [instance(s["flat"], Color=rgb, Roughness=0.7, Metallic=0.0) for i, rgb in enumerate(MASKS)]
    s["m_face"] = instance(s["face"], Tex=s["faces"][0], Tint=(1, 1, 1), Roughness=0.4)
    s["m_chrome"] = instance(s["chrome"], Env=s["envs"][0], Noise=s["noise"], Blob=(0.01, 0.01, 0.01))
    s["m_tiled"] = [instance(s["tiled"], Tex=s["tiles"][0], Tint=(1, 1, 1)) for i in range(3)]
    s["m_flat"] = {
        key: instance(s["flat"], Color=(0.5, 0.5, 0.5), Roughness=0.5, Metallic=0.0)
        for key in ("gap", "halo", "metal", "grip", "knob", "finger", "screw", *(f"box{i}" for i in range(10)))
    }
    s["appliance"] = {}
    for name in APPLIANCES:
        path = f"/RammsAssets/Furniture/DojoParts/Blueprints/BP_{name}"
        if LIB.does_asset_exist(path):
            s["appliance"][name] = LIB.load_blueprint_class(path)
    u.AutomationUtilsBlueprintLibrary.finish_all_asset_compilation()
    return s


BODIES, LIGHTS, LENT, PARKED = [], [], [], {}


def lend(pool, make):
    """An actor from the pool, shown. Actors are kept and reused: in the editor, spawning and
    destroying them slows with every actor the level has ever held (14 ms a frame more every
    100 frames, measured 2026-12-08), which a 20,000-frame batch cannot afford."""
    a = pool.pop() if pool else make()
    a.root_component.set_visibility(True, False)
    LENT.append((pool, a))
    return a


def give_back():
    while LENT:
        pool, a = LENT.pop()
        a.root_component.set_visibility(False, False)
        pool.append(a)


def new_body():
    a = ACTORS.spawn_actor_from_object(CUBE, u.Vector(0, 0, 0), u.Rotator())
    a.tags = [TAG]
    a.static_mesh_component.set_mobility(u.ComponentMobility.MOVABLE)
    return a


def new_light():
    a = ACTORS.spawn_actor_from_class(u.RectLight, u.Vector(0, 0, 0), u.Rotator())
    a.tags = [TAG]
    a.root_component.set_mobility(u.ComponentMobility.MOVABLE)
    return a


def body(mesh, surface, xyz, scale=(1.0, 1.0, 1.0), rotation=None, cls=0):
    a = lend(BODIES, new_body)
    c = a.static_mesh_component
    c.set_static_mesh(mesh)
    for slot in range(c.get_num_materials()):
        c.set_material(slot, surface)
    a.set_actor_location_and_rotation(u.Vector(*xyz), rotation or u.Rotator(), False, True)
    a.set_actor_scale3d(u.Vector(*scale))
    return a, [c], cls


def box(surface, low, high, rotation=None):
    """An engine cube spanning low..high (cm)."""
    centre = [(a + b) / 2 for a, b in zip(low, high, strict=True)]
    return body(CUBE, surface, centre, [abs(b - a) / 100 for a, b in zip(low, high, strict=True)], rotation)


def light(xyz, aim, lumens, size, temperature):
    a = lend(LIGHTS, new_light)
    a.set_actor_location_and_rotation(
        u.Vector(*xyz), u.MathLibrary.find_look_at_rotation(u.Vector(*xyz), u.Vector(*aim)), False, True
    )
    c = a.root_component
    for key, value in dict(
        intensity_units=u.LightUnits.LUMENS,
        intensity=lumens,
        source_width=size,
        source_height=size * 0.7,
        attenuation_radius=700.0,
        use_temperature=True,
        temperature=temperature,
    ).items():
        c.set_editor_property(key, value)
    return a


def projection():
    plane = u.Plane  # +0.5: a ray through pixel centre (CX, CY) lands on that pixel's centre
    return u.Matrix(
        x_plane=plane(2 * FX / WIDTH, 0, 0, 0),
        y_plane=plane(0, 2 * FY / HEIGHT, 0, 0),
        z_plane=plane(2 * (CX + 0.5) / WIDTH - 1, 1 - 2 * (CY + 0.5) / HEIGHT, 0, 1),
        w_plane=plane(0, 0, 0.5, 0),
    )


def pixel(camera, xyz):
    """The pixel (centres at integers) a world point lands on, and its depth along the axis."""
    d = u.Vector(*xyz) - camera.get_actor_location()
    f, r, up = camera.get_actor_forward_vector(), camera.get_actor_right_vector(), camera.get_actor_up_vector()
    z = d.dot(f)
    if z < 1.0:
        return None
    return [FX * d.dot(r) / z + CX, CY - FY * d.dot(up) / z, z]


def capture(component, target, folder, name, source, warmup):
    component.set_editor_property("capture_source", source)
    component.set_editor_property("texture_target", target)
    for _ in range(warmup):
        component.capture_scene()
    u.RenderingLibrary.export_render_target(WORLD, target, str(folder), name + ".png")


def cream(rng):
    tone = rng.uniform(0.66, 1.0)
    return (tone * rng.uniform(0.95, 1.0), tone * rng.uniform(0.96, 1.0), tone * rng.uniform(0.86, 1.0))


def paint(rng):
    """A wall or furniture colour: mostly greys and muted tones, as rooms are."""
    grey = rng.uniform(0.03, 0.85)
    spread = 0.12 if rng.random() < 0.75 else 0.5
    return tuple(min(1.0, max(0.01, grey + rng.uniform(-spread, spread))) for _ in range(3))


def comfee(rng, s, kind):
    """The Comfee's front at the origin. Returns its items, the button centres and what was drawn."""
    choices = [i for i, f in enumerate(FACES["faces"]) if (f["kind"] == "comfee") == (kind != "decoy")]
    index = rng.choice(choices)
    tint = cream(rng)
    tune(s["m_face"], Tex=s["faces"][index], Tint=tint, Roughness=rng.uniform(0.25, 0.7))
    metal = s["m_flat"]["metal"]
    tune(metal, Color=(0.9, 0.9, 0.92), Roughness=rng.uniform(0.05, 0.3), Metallic=1.0)
    mirror = rng.random() < 0.9  # the unlit mirror; else lit metal, for variety
    chrome = s["m_chrome"] if mirror else metal
    blob = rng.uniform(0.0, 0.04)
    info = dict(
        face=index,
        mirror=mirror,
        env=rng.randrange(len(s["envs"])),
        spin=rng.random(),
        gain=rng.uniform(1.0, 3.5),
        blob_deg=rng.uniform(15, 58),
        blob_noise=rng.uniform(0.0, 0.5),
        radius=rng.uniform(0.50, 0.75),
        height=rng.uniform(0.08, 0.40),
        gap=rng.uniform(0.04, 0.15),
        halo=rng.uniform(0.06, 0.22),
        dome=rng.choice(DOMES),
        standoff=rng.uniform(2.8, 4.2),
    )
    tune(s["m_flat"]["gap"], Color=(rng.uniform(0.005, 0.08),) * 3, Roughness=0.8, Metallic=0.0)
    shade = rng.uniform(0.72, 1.12)
    tune(s["m_flat"]["halo"], Color=tuple(min(1.0, c * 0.9 * shade) for c in tint), Roughness=0.5, Metallic=0.0)
    tune(s["m_flat"]["grip"], Color=(rng.uniform(0.004, 0.05),) * 3, Roughness=rng.uniform(0.3, 0.8), Metallic=0.0)
    tune(
        s["m_flat"]["knob"],
        Color=tuple(min(1.0, c * 0.92) for c in tint),
        Roughness=rng.uniform(0.2, 0.6),
        Metallic=0.0,
    )
    info["blob_rgb"] = blob
    mesh = s["mesh"]
    left, top, right, bottom = FACE
    items = [box(s["m_face"], (0.0, left, -bottom), (36.0, right, -top))]
    items += [
        body(mesh["KnobBezel"], chrome, (0, 0.13, 5.63), rotation=AXIS_OUT),
        body(mesh["KnobCap"], s["m_flat"]["knob"], (0, 0.13, 5.63), rotation=AXIS_OUT),
        body(mesh["DisplayBezel"], chrome, (0, 0.35, 12.64), rotation=AXIS_OUT),
    ]
    out = info["standoff"]
    for z in (12.9, -2.9):
        items.append(body(mesh["HandleEnd"], chrome, (-out, -7.76, z - 0.45)))
        items.append(box(metal, (-out, -8.3, z - 0.5), (0.0, -7.2, z + 0.5)))
    items.append(body(mesh["HandleGrip"], s["m_flat"]["grip"], (-out, -7.76, 0.0)))
    centres = []
    for i, (bx, by) in enumerate(FACES["faces"][index]["buttons"]):
        y, z = bx / 10, -by / 10
        centres.append((0.0, y, z))
        a, g, h = info["radius"], info["gap"], info["halo"]
        items += [
            body(mesh["Disc"], s["m_flat"]["halo"], (-0.01, y, z), (a + g + h, a + g + h, 1), AXIS_OUT),
            body(mesh["Disc"], s["m_flat"]["gap"], (-0.02, y, z), (a + g, a + g, 1), AXIS_OUT),
            body(mesh[info["dome"]], chrome, (-0.03, y, z), (a, a, info["height"]), AXIS_OUT, cls=i + 1),
        ]
    return items, centres, info


def surroundings(rng, s):
    """Counter, backsplash, a pillar and a room of boxes to the right, as in the real pictures."""
    tiled = s["m_tiled"]
    tune(tiled[0], Tex=rng.choice(s["tiles"]), Tint=cream(rng), Tile=rng.uniform(3, 9), Roughness=rng.uniform(0.3, 0.8))
    tune(tiled[1], Tex=rng.choice(s["woods"]), Tint=(1, 1, 1), Tile=rng.uniform(1, 4), Roughness=rng.uniform(0.3, 0.8))
    tune(tiled[2], Tex=rng.choice(s["woods"] + s["tiles"]), Tint=cream(rng), Tile=rng.uniform(2, 12), Roughness=0.6)
    boxes = [s["m_flat"][f"box{i}"] for i in range(10)]
    for b in boxes:
        tune(b, Color=paint(rng), Roughness=rng.uniform(0.2, 0.9), Metallic=0.0)
    counter = FACE[3] * -1 - rng.uniform(0.6, 1.6)
    items = [
        box(rng.choice([tiled[1], boxes[0]]), (-rng.uniform(4, 30), -140, counter - 4), (70, 90, counter)),
        box(rng.choice([tiled[0], boxes[1]]), (rng.uniform(40, 70), -300, -100), (75, 300, 260)),
        box(tiled[2], (-400, -400, -100), (700, 700, -92)),
        box(boxes[2], (-10, -150, -92), (68, 95, counter - 4)),
    ]
    if rng.random() < 0.6:  # the pillar beside the microwave
        y = rng.uniform(6, 40)
        items.append(box(boxes[3], (rng.uniform(5, 40), y, -100), (60, y + rng.uniform(6, 15), 260)))
    for i in range(rng.randint(2, 6)):  # doors, bins and walls across the room
        x, y, w, h = rng.uniform(60, 500), rng.uniform(20, 420), rng.uniform(20, 160), rng.uniform(40, 240)
        items.append(box(boxes[4 + i], (x, y, -92), (x + rng.uniform(5, 60), y + w, -92 + h)))
    for _ in range(rng.randint(0, 3)):  # things on the counter
        x, y, w = rng.uniform(-3, 30), rng.choice([rng.uniform(-130, -50), rng.uniform(10, 80)]), rng.uniform(3, 14)
        items.append(box(rng.choice(boxes), (x, y, counter), (x + w, y + w, counter + rng.uniform(2, 20))))
    return items


def fingers(rng, s, camera, rotation):
    """The gripper's fingertips, always low in the wrist camera's view: two black pads about
    10 cm ahead, closed (as on every press) or apart, sometimes high enough to hide buttons."""
    tune(s["m_flat"]["finger"], Color=(rng.uniform(0.004, 0.035),) * 3, Roughness=rng.uniform(0.3, 0.8), Metallic=0.0)
    tune(s["m_flat"]["screw"], Color=(rng.uniform(0.15, 0.6),) * 3, Roughness=0.3, Metallic=1.0)
    f, r, up = camera.get_actor_forward_vector(), camera.get_actor_right_vector(), camera.get_actor_up_vector()
    eye = camera.get_actor_location()
    ahead = rng.uniform(8.0, 12.0)
    # The pads' far top edge, as its drop below the optical axis over its distance: 0.43 in the
    # real frames (the frame ends at 0.49), sometimes higher so that the pads hide buttons.
    slope = rng.uniform(0.40, 0.49) if rng.random() < 0.8 else rng.uniform(0.2, 0.40)
    drop = slope * (ahead + 1.5)
    apart = 0.0 if rng.random() < 0.75 else rng.uniform(0.5, 4.5)
    side = rng.uniform(-1.2, 1.2)
    wide, tall = rng.uniform(1.0, 1.9), rng.uniform(1.6, 2.6)
    items = []
    for sign in (-1, 1):
        at = eye + f * ahead + r * (side + sign * (apart + wide) / 2) - up * (drop + tall / 2)
        items.append(body(CUBE, s["m_flat"]["finger"], (at.x, at.y, at.z), (0.03, wide / 100, tall / 100), rotation))
        if rng.random() < 0.5:
            at = at - f * 1.0 + up * (tall / 2) + r * (sign * rng.uniform(-0.3, 0.3))
            items.append(body(SPHERE, s["m_flat"]["screw"], (at.x, at.y, at.z), (0.0025, 0.0025, 0.002), rotation))
    return items, dict(ahead=ahead, drop=drop, apart=apart, side=side)


def aim_camera(rng, camera, target, reach, roll, spread, fixed=None, steep=False):
    """Put the camera `reach` cm from `target` at a random angle off the panel's normal and turn
    it so the target lands somewhere in the frame (spread: fraction of the frame), then roll."""
    az, el = math.radians(rng.uniform(-50, 50)), math.radians(rng.uniform(-25, 45))
    if fixed:
        az, el = math.radians(rng.uniform(-4, 4)), math.radians(rng.uniform(2, 8))
    elif steep:
        az, el = math.radians(rng.uniform(-30, 30)), math.radians(rng.uniform(15, 55))
    back = (-math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))  # from the target to the eye
    eye = [t + reach * b for t, b in zip(target, back, strict=True)]
    level = u.MathLibrary.find_look_at_rotation(u.Vector(*eye), u.Vector(*target))
    camera.set_actor_location_and_rotation(u.Vector(*eye), level, False, True)
    f, r, up = camera.get_actor_forward_vector(), camera.get_actor_right_vector(), camera.get_actor_up_vector()
    du, dv = fixed or (rng.uniform(-spread, spread) * WIDTH / 2, rng.uniform(-spread, spread) * HEIGHT / 2)
    look = u.Vector(*eye) + f * reach - r * (du / FX * reach) + up * (dv / FY * reach)
    rotation = u.MathLibrary.find_look_at_rotation(u.Vector(*eye), look)
    rotation.roll = roll
    camera.set_actor_location_and_rotation(u.Vector(*eye), rotation, False, True)
    return rotation, dict(eye=eye, azimuth=math.degrees(az), elevation=math.degrees(el), range_cm=reach, roll=roll)


def frame(index, s, camera, rgb_target, mask_target, folder):
    rng = random.Random(SEED + index)
    clock = [time.perf_counter()]
    kind = (
        "block"
        if MATCH
        else rng.choices(["block", "far", "aside", "decoy", "appliance", "empty"], [68, 12, 6, 5, 6, 3])[0]
    )
    items, centres, info = [], [], {}
    if kind in ("block", "far", "aside", "decoy"):
        items, centres, info = comfee(rng, s, kind)
    elif kind == "appliance":
        name = rng.choice(sorted(s["appliance"]))
        yaw = rng.choice([0, 90, 180, 270])
        if name not in PARKED:  # kept out of sight below the floor between its frames
            a = ACTORS.spawn_actor_from_class(s["appliance"][name], u.Vector(0, 0, PARK), u.Rotator())
            a.tags = [TAG]
            parts = list(a.get_components_by_class(u.StaticMeshComponent))
            PARKED[name] = (a, parts, [[c.get_material(i) for i in range(c.get_num_materials())] for c in parts])
        appliance = PARKED[name]
        appliance[0].set_actor_location_and_rotation(
            u.Vector(25, rng.uniform(-10, 10), FACE[3] * -1 - 1),
            u.Rotator(pitch=0.0, yaw=float(yaw), roll=0.0),
            False,
            True,
        )
        items.append((appliance[0], appliance[1], 0))
        info = dict(appliance=name, yaw=yaw)
    items += surroundings(rng, s)
    roll = rng.uniform(-15, 15) if rng.random() < 0.55 else rng.uniform(-180, 180)
    for _ in range(12):
        if MATCH:  # the four real staged looks, for the side-by-side sheet
            reach, du, dv = MATCH[index % len(MATCH)]
            rotation, view = aim_camera(rng, camera, (0.0, 0.0, 0.0), reach, 0.0, 0.0, fixed=(du, dv))
            points = [pixel(camera, c) for c in centres]
            break
        steep = STEEP and kind == "block"
        if steep:
            reach, target, spread = rng.uniform(20, 38), (0.0, rng.uniform(-1, 1), -1.0 + rng.uniform(-1, 1)), 0.6
        elif kind == "block":
            reach = rng.uniform(20, 60) if rng.random() < 0.93 else rng.uniform(14, 20)
            target, spread = (0.0, rng.uniform(-1, 1), -1.0 + rng.uniform(-1, 1)), 0.95
        elif kind == "far":
            reach, target, spread = rng.uniform(60, 120), (0.0, rng.uniform(-20, 2), rng.uniform(-3, 12)), 0.8
        elif kind == "aside":  # the handle, the door or the display, with the buttons out of view
            reach = rng.uniform(15, 45)
            target, spread = (
                rng.choice([(0.0, -7.8, rng.uniform(0, 12)), (0.0, -22.0, 5.0), (0.0, 0.3, 12.6), (0.0, -7.8, 13.0)]),
                0.5,
            )
        else:
            reach, target, spread = rng.uniform(20, 110), (0.0, rng.uniform(-25, 5), rng.uniform(-6, 18)), 0.8
        rotation, view = aim_camera(rng, camera, target, reach, roll, spread, steep=steep)
        points = [pixel(camera, c) for c in centres]
        inside = sum(p is not None and 0 <= p[0] < WIDTH and 0 <= p[1] < HEIGHT for p in points)
        wanted = {"block": inside >= (5 if rng.random() < 0.85 else 1), "far": inside == 5, "aside": inside == 0}
        if wanted.get(kind, True):
            break
    hand = {}
    if rng.random() < 0.85:
        more, hand = fingers(rng, s, camera, rotation)
        items += more
    exposure = rng.uniform(-5.6, -4.0)
    if centres and info["mirror"]:  # the mirror is unlit: its brightness is set against the exposure
        tune(
            s["m_chrome"],
            Env=s["envs"][info["env"]],
            Spin=info["spin"],
            Gain=9.0 * info["gain"] * 2.0 ** (-exposure),
            BlobCos=math.cos(math.radians(info["blob_deg"])),
            BlobNoise=info["blob_noise"],
            Blob=tuple(info["blob_rgb"] * 2.0 ** (-exposure) for _ in range(3)),
        )
    warm = rng.uniform(3600, 6800)
    lights = [  # a ceiling panel that always lights the front, a key light anywhere, and up to two more
        light(
            (rng.uniform(-160, -40), rng.uniform(-80, 80), rng.uniform(170, 240)),
            (0, -10, 5),
            rng.uniform(1500, 5000),
            rng.uniform(80, 220),
            warm,
        ),
        light(
            (rng.uniform(-220, -30), rng.uniform(-160, 160), rng.uniform(40, 230)),
            (0, -10, 5),
            rng.uniform(300, 2600),
            rng.uniform(20, 120),
            warm + rng.uniform(-600, 600),
        ),
    ]
    for _ in range(rng.randint(0, 2)):
        lights.append(
            light(
                (rng.uniform(-300, 40), rng.uniform(-250, 250), rng.uniform(100, 240)),
                (rng.uniform(0, 60), 0, 0),
                rng.uniform(200, 1400),
                rng.uniform(30, 150),
                rng.uniform(3200, 6800),
            )
        )
    component = camera.get_component_by_class(u.SceneCaptureComponent2D)
    post = u.PostProcessSettings()
    for key, value in dict(
        auto_exposure_method=u.AutoExposureMethod.AEM_MANUAL,
        auto_exposure_apply_physical_camera_exposure=False,
        auto_exposure_bias=exposure,
        motion_blur_amount=0.0,
        lumen_final_gather_quality=3.0,
    ).items():
        post.set_editor_property(f"override_{key}", True)
        post.set_editor_property(key, value)
    component.set_editor_property("post_process_settings", post)
    name = f"{index:06d}"
    clock.append(time.perf_counter())
    capture(component, rgb_target, folder, name + "_rgb", u.SceneCaptureSource.SCS_FINAL_COLOR_LDR, 6)
    clock.append(time.perf_counter())
    for _, components, cls in items:
        for c in components:
            for slot in range(c.get_num_materials()):
                c.set_material(slot, s["mask"][cls])
    capture(component, mask_target, folder, name + "_mask", u.SceneCaptureSource.SCS_BASE_COLOR, 1)
    clock.append(time.perf_counter())
    give_back()
    if kind == "appliance":
        for c, surfaces in zip(appliance[1], appliance[2], strict=True):
            for slot, surface in enumerate(surfaces):
                c.set_material(slot, surface)
        appliance[0].set_actor_location(u.Vector(0, 0, PARK), False, True)
    clock.append(time.perf_counter())
    ms = [round(1000 * (b - a)) for a, b in zip(clock, clock[1:], strict=False)]  # build, colour, classes, clear
    return dict(
        index=index,
        ms=ms,
        kind=kind,
        keypoints=points,
        exposure=exposure,
        n_lights=len(lights),
        fingers=hand,
        **view,
        **info,
    )


SHARED = None  # built once a job: editor-jobs.py calls main() a chunk of frames at a time


def main(start=None, count=None):
    global SHARED
    first = int(os.getenv("BTN_START", "0"))
    start = first if start is None else start
    count = int(os.getenv("BTN_COUNT", "30")) if count is None else count
    folder = ROOT / os.getenv("BTN_OUTPUT", "samples")
    folder.mkdir(exist_ok=True)
    if SHARED is None:
        SHARED = s = shared()
        s["camera"] = ACTORS.spawn_actor_from_class(u.SceneCapture2D, u.Vector(0, 0, 0), u.Rotator())
        s["camera"].tags = [TAG]
        comp = s["camera"].get_component_by_class(u.SceneCaptureComponent2D)
        for key, value in dict(
            capture_every_frame=False,
            capture_on_movement=False,
            always_persist_rendering_state=True,
            use_custom_projection_matrix=True,
            custom_projection_matrix=projection(),
            post_process_blend_weight=1.0,
        ).items():
            comp.set_editor_property(key, value)
        s["targets"] = [
            u.RenderingLibrary.create_render_target2d(WORLD, WIDTH, HEIGHT, u.TextureRenderTargetFormat.RTF_RGBA8)
            for _ in range(2)
        ]
    s = SHARED
    with (folder / "manifest.jsonl").open("w" if start == first else "a") as out:
        for index in range(start, start + count):
            print(json.dumps(frame(index, s, s["camera"], *s["targets"], folder)), file=out, flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        (ROOT / "error.txt").write_text(traceback.format_exc())
        raise
    finally:
        u.SystemLibrary.quit_editor()
