"""The capability's offline tests: no ROS. From the repo root:

uv run --no-project --with numpy --with pytest --with opencv-python-headless --with pillow \
    python3 -m pytest -q \
    capabilities/fridge_peering_mode/test

The pure modules (items, rows, gestures, annotate, shelf_view, obstacles) import as
`fridge_peering_mode.<module>`: the package's __init__ is empty and they import no ROS.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# the demo's UI toolkit, vendored (shared/ramms_ui_tools): annotate.py and the feed draw with it
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "shared" / "ramms_ui_tools"))
