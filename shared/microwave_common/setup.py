from setuptools import setup

setup(
    name="microwave_common",
    version="0.1.0",
    packages=["microwave_common"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/microwave_common"]),
        ("share/microwave_common", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    description="Microwave geometry and directional planning shared by grab and place.",
)
