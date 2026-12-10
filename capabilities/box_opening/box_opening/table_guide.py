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


def line_up(engine, ctx, ui, topics, log, sweet_xy, tolerance, timeout_s, reachable=None):
    """The guide until the person presses Open (or Stop): the shared guide's run. `topics`: the scene camera's
    (colour, depth, camera_info); `tolerance`: (along m, across m, yaw deg). Raises TimeoutError where no one lines
    up within `timeout_s`. `reachable` (reach_check's): lined up once the container is in the arm's reach."""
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
        reachable=reachable,
    )
