from setuptools import setup

package_name = "microwave_grab"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    # the user's boxes the drive-out's return is checked against (body_check.py; make sync-chair)
    package_data={package_name: ["chair/*.yaml", "chair/SOURCE"]},
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", [f"launch/{package_name}.launch.py"]),
        (f"share/{package_name}/models", ["models/food_container_brim_seg.pt"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    description="Grab the container from the open microwave (CapabilityEngine + self.arm).",
    entry_points={
        "console_scripts": [
            f"{package_name}_node = {package_name}.{package_name}_node:main",
            f"build_brim_engine = {package_name}.brim_engine:main",
        ]
    },
)
