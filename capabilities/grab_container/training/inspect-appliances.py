import json
from pathlib import Path

import unreal as u

root = Path(__file__).resolve().parent
base = "/RammsAssets/Furniture/DojoParts"
lib = u.EditorAssetLibrary
actors = u.get_editor_subsystem(u.EditorActorSubsystem)
result = {}
export_dir = root / "appliance-meshes"
export_dir.mkdir(exist_ok=True)
for name in ("fridge", "minifridge", "microwave", "microwave_2", "microwave_3", "microwave_4", "microwave_5"):
    record = {}
    for path in lib.list_assets(f"{base}/Meshes/{name}", recursive=True):
        asset = lib.load_asset(path)
        if isinstance(asset, u.StaticMesh):
            if name in ("fridge", "minifridge", "microwave", "microwave_5"):
                task = u.AssetExportTask()
                task.object = asset
                task.filename = str(export_dir / f"{asset.get_name()}.obj")
                task.automated = True
                task.prompt = False
                task.replace_identical = True
                task.exporter = u.StaticMeshExporterOBJ()
                u.Exporter.run_asset_export_task(task)
            record[asset.get_name()] = [
                str(asset.get_bounding_box()),
                [str(m.material_slot_name) for m in asset.static_materials],
            ]
    path = f"{base}/Blueprints/BP_{name}"
    if lib.does_asset_exist(path):
        a = actors.spawn_actor_from_class(lib.load_blueprint_class(path), u.Vector())
        record["blueprint"] = [
            (
                c.get_name(),
                c.get_editor_property("static_mesh").get_name() if c.get_editor_property("static_mesh") else "",
                str(c.get_world_location()),
                str(c.get_world_rotation()),
            )
            for c in a.get_components_by_class(u.StaticMeshComponent)
        ]
        actors.destroy_actor(a)
    result[name] = record
(root / "appliances.json").write_text(json.dumps(result, indent=2))
u.EditorPythonScripting.set_keep_python_script_alive(True)
import runpy  # noqa: E402 -- after the export above, as the editor runs this file top to bottom

runpy.run_path(str(root / "cavity-jobs.py"), run_name="__main__")
