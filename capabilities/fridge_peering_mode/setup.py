from setuptools import setup

package_name = "fridge_peering_mode"

setup(
    name=package_name,
    version="0.1.0",
    # strategies/: the grab pipeline's per-item strategies (docs/grab-pipeline-spec.md)
    packages=[package_name, f"{package_name}.strategies"],
    # the chair and user boxes cuRobo plans around (body_layers.py): the robot's planner layers,
    # copied by `make sync-chair` (chair/SOURCE). The feed's fonts come with ramms_ui_tools.
    package_data={package_name: ["chair/*.yaml", "chair/SOURCE"]},
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", [f"launch/{package_name}.launch.py"]),
        (f"share/{package_name}/models", ["models/yoloe_can_pe.pt"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    entry_points={"console_scripts": [f"{package_name}_node = {package_name}.node:main"]},
)
