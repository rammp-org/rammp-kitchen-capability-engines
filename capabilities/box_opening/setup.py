import os
from glob import glob

from setuptools import find_packages, setup

package_name = "box_opening"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", [f"launch/{package_name}.launch.py"]),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
        (os.path.join("share", package_name, "config", "containers"), glob("config/containers/*.yaml")),
        # the lid maps (tasks/lid_map_build), a directory each
        *[(os.path.join("share", package_name, d), glob(os.path.join(d, "*"))) for d in glob("config/lid_maps/*")],
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    description="Open the food container: press its button, take its lid off, set it down (CapabilityEngine).",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "box_opening_node = box_opening.node:main",
            # the command line open_box runs (also for attended runs by hand)
            "press_demo = box_opening.tasks.press_demo:main",
            # attended bring-up by hand, not actions: the arm home from where it holds, and the checks
            "home_arm = box_opening.tasks.home_arm:main",
            "preflight = box_opening.tasks.preflight:main",
            # a wrist detection set from live frames, and a Foxglove view of where the lid would go
            "record_detection_set = box_opening.tasks.record_detection_set:main",
            "lid_room_view = box_opening.tasks.lid_room_view:main",
            # the line-up's boundary: where a press plans, asked away from the arm (moves nothing)
            "reach_probe = box_opening.tasks.reach_probe:main",
            # the line-up's eyes: the scene camera's sightings of the container, a line each (moves nothing)
            "box_watch = box_opening.tasks.box_watch:main",
            # open_box from a terminal, for a goal with no UI: sends the goal, shows what the node says (a
            # line-up's instructions and its question) and sends the y or n typed (moves nothing itself)
            "open_box_terminal = box_opening.tasks.open_box_terminal:main",
            # the lid map (tasks/lid_map): the carry from the lid's holding pose to every spot of the counter,
            # planned with the planner up (moves nothing)
            "lid_map_build = box_opening.tasks.lid_map_build:main",
        ]
    },
)
