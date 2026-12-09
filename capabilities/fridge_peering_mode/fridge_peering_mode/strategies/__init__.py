"""The grab pipeline's item strategies (docs/grab-pipeline-spec.md, "The strategy interface").

Workstream B owns this module and its registry; this is the spec's protocol as written, so
strategies/container.py can be built and tested against it until B's lands.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class GraspStrategy(Protocol):
    route: str  # shelf_grab.CAN / CUP / TAKE_OUT

    def warm(self, item, front, cfg, wrist) -> None:  # step 2, in a thread; idempotent
        ...

    def pre_look(self, item, front, cfg) -> np.ndarray:  # the tool pose (4x4, arm frame)
        ...

    def grasp(
        self, item, front, cfg, arm, ctx, log
    ) -> dict:  # step 3; GrabRefused if nothing moved
        ...
