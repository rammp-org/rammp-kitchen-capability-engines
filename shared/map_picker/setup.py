from setuptools import setup

package_name = "map_picker"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Sean Li",
    maintainer_email="yuchengli008@gmail.com",
    description="A preplanned map of table spots shown live on the scene camera's image.",
)
