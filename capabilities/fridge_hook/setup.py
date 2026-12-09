from setuptools import setup

package_name = "fridge_hook"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name, f"{package_name}._door"],
    # the handle model door_normal fits; the hook's plan library (plan_library)
    package_data={package_name: ["RAMMP.Fridge.Handle5.STL", "hook_library.jsonl"]},
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml", "rammp-alternative.yaml"]),
        (f"share/{package_name}/launch", [f"launch/{package_name}.launch.py"]),
        (f"share/{package_name}/models", ["models/fridge_handle_seg.pt"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="David Yi",
    maintainer_email="dhyi@andrew.cmu.edu",
    description="Fridge door opening and closing on RAMMP's arm driver (CapabilityEngine + self.arm).",
    entry_points={
        "console_scripts": [
            f"fridge_node = {package_name}.node:main",
            f"build_handle_engine = {package_name}.handle_model:main",
        ]
    },
)
