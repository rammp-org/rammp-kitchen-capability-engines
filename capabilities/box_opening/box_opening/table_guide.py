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


def line_up(engine, ctx, ui, topics, log, sweet_xy, tolerance, timeout_s):
    """The guide until the person presses Open (or Stop): the shared guide's run. `topics`: the scene camera's
    (colour, depth, camera_info); `tolerance`: (along m, across m, yaw deg). Raises TimeoutError where no one lines
    up within `timeout_s`."""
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
    )
