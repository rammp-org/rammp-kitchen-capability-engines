from setuptools import setup

package_name = "ramms_ui_tools"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    # the feed's fonts: Lexend SemiBold (the default) and Quicksand Bold, SIL Open Font License
    package_data={package_name: ["fonts/*.ttf", "fonts/*.txt"]},
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml", "SOURCE"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    description="Engine frames on RammpUI's camera overlay feed (vendored, see SOURCE)",
)
