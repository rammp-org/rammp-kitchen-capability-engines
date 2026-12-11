from setuptools import setup

package_name = "table_line_up"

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
    maintainer="Sarvesh Prajapati",
    maintainer_email="sarvesh101p@gmail.com",
    description="The chair's line-up with a table before a grab or a place, on the UI.",
)
