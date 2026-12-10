"""Box opening's line-up with the table on the UI (ui_line_up_table): the shared table line-up guide
(shared/table_line_up, as grab_container and place_container use it), with box opening's own task.

The person drives the chair, guided on the camera overlay by odom3d's table and container held fixed in odom, until
the container sits at `sweet` (arm_mount, the arm's best place for the open), then presses Open. Open is offered
only once the chair is lined up: box opening has no "Open anyway" (the owner, 12-10). Nothing here moves the arm or
the chair. No ROS imports: the tests load it as it is.
"""

from table_line_up import guide as line_up_guide
from table_line_up import run as line_up_run


def open_task(sweet_xy):
    """The guide's task for an open: the food container at `sweet_xy` (arm_mount, m), the chair square to the table,
    Open once lined up and no other button."""
    x, y = (float(v) for v in sweet_xy)
    return line_up_guide.Task(
        "open", "Line up with the table", "the container", ("food container",), (x, y), "Open", ""
    )


def reach_check(container_path, urdf_path):
    """A callable (x, y in arm_mount, the table's top z) -> bool: whether the lid of the container standing there
    is inside the arm's reach for opening it -- reach_press.out_of_reach, the bound the run itself refuses a
    reach on before any planner is asked -- or None where the arm's URDF cannot be read."""
    from pathlib import Path

    if not Path(urdf_path).is_file():
        return None
    from box_opening.models.container import ContainerModel
    from box_opening.runtime import approach
    from box_opening.tasks import reach_press

    model = ContainerModel.load(str(container_path))
    approach.set_chain_root("arm_mount", str(urdf_path))
    if not approach.chain_ready()[0]:
        return None
    height = float(model.dims[2])

    def reachable(xyz):
        x, y, table_z = (float(v) for v in xyz)
        return not reach_press.out_of_reach(model, (x, y, table_z + height))

    return reachable


def largest_rect(ok):
    """The largest axis-aligned rectangle of True cells in the 2D bool array `ok`: (i0, i1, j0, j1), inclusive,
    or None where no cell is True."""
    n, m = ok.shape
    h, best = [0] * m, (0, None)
    for i in range(n):
        for j in range(m):
            h[j] = h[j] + 1 if ok[i, j] else 0
        stack = []
        for j in range(m + 1):
            cur, start = (h[j] if j < m else 0), j
            while stack and stack[-1][1] >= cur:
                s, hh = stack.pop()
                if hh * (j - s) > best[0]:
                    best = (hh * (j - s), (i - hh + 1, i, s, j - 1))
                start = s
            stack.append((start, cur))
    return best[1]


def reach_zone(container_path, urdf_path, step=0.025, xs=(0.2, 1.0), ys=(-0.6, 0.6)):
    """A callable (the table's top z in arm_mount) -> (x0, x1, y0, y1): the largest rectangle (arm_mount, m) of
    container positions, every one of them asked on a `step` grid, from which the arm can open the box
    (reach_check) -- or None where reach_check has no URDF."""
    import numpy as np

    reachable = reach_check(container_path, urdf_path)
    if reachable is None:
        return None
    xv = np.arange(xs[0], xs[1] + 1e-9, step)
    yv = np.arange(ys[0], ys[1] + 1e-9, step)

    def zone(table_z):
        ok = np.array([[reachable((x, y, table_z)) for y in yv] for x in xv], bool)
        r = largest_rect(ok)
        if r is None:
            return None
        i0, i1, j0, j1 = r
        return float(xv[i0]), float(xv[i1]), float(yv[j0]), float(yv[j1])

    return zone


def line_up(engine, ctx, ui, topics, log, sweet_xy, tolerance, timeout_s, zone=None):
    """The guide until the person presses Open (or Stop): the shared guide's run. `topics`: the scene camera's
    (colour, depth, camera_info); `tolerance`: (along m, across m, yaw deg). Raises TimeoutError where no one lines
    up within `timeout_s`. `zone` (reach_zone's): the square drawn where the arm can open the box from, lined up
    once the container is inside it."""
    along, across, yaw_deg = (float(v) for v in tolerance)
    return line_up_run.run(
        engine,
        ctx,
        ui,
        open_task(sweet_xy),
        tuple(topics),
        log,
        timeout_s=float(timeout_s),
        tolerance=line_up_guide.Tolerance(along, across, yaw_deg),
        zone=zone,
    )
