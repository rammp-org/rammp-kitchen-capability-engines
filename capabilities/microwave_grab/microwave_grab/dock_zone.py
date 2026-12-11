"""Microwave docking geometry and chair instructions, independent of ROS."""

from math import atan2, cos, degrees, isfinite, radians, sin

AXES = ("depth_m", "lateral_m", "yaw_deg")
# Gen1.5, midpoint of the drive wheels in the recorded layer_mebot_platform.yaml.
# The front casters are at +x and the left drive wheel is at +y in arm_mount.
DRIVE_CENTRE = (-0.11595, -0.284325)

# Where the take-out plans, owned by the capability (as the microwave opener's start_placement.json): the opening's
# centre ahead of / left of arm_mount and its inward heading. From the twin sweep of 12-10 (27 spots, the gen_1_5
# arm at its 0.572 m mount, the holder on the turntable's centre, the door square): every spot 0.925-1.0 m ahead and
# 5-30 cm right took the container out; nearer than 0.925 m the carry home hits J4's limit (0.86, 0.90 refused),
# 40 cm right refused. Right of 15 cm the forearm passes the open door at 4-5 mm on the longer stand-offs, so those
# pass on a shorter one (slower): TARGET, 10 cm right, keeps the door clear. The zone is what the floor box accepts;
# outside it, Take out anyway lets the take-out's own planning decide.
ZONE = ((0.925, 1.0), (-0.25, -0.05), (-5.0, 5.0))
TARGET = (0.955, -0.10, 0.0)


def pose_from_fit(fit):
    """Return opening centre x/y and inward heading in arm_mount."""
    corners = fit["opening_corners"]
    x, y = (float(sum(corner[i] for corner in corners) / 4) for i in (0, 1))
    axis_x, axis_y = fit["insertion_axis"][:2]
    if len(corners) != 4 or not all(map(isfinite, (x, y, axis_x, axis_y))) or (axis_x == axis_y == 0):
        raise ValueError("dock pose requires four finite opening corners and a horizontal insertion heading")
    return x, y, degrees(atan2(axis_y, axis_x))


def assess(pose, bounds, prefer_axis=None):
    """Signed distance to the nearest face per axis. A negative margin is a miss."""
    limits = []
    for axis, pair in zip(AXES, bounds, strict=True):
        if pair is None or len(pair) != 2 or not all(map(isfinite, pair)) or pair[0] >= pair[1]:
            raise ValueError(f"dock_{axis} must be two finite numbers in increasing order")
        limits.append(tuple(pair))
    margins = [min(value - lo, hi - value) for value, (lo, hi) in zip(pose, limits, strict=True)]
    result = dict(
        pose=dict(zip(AXES, pose, strict=True)),
        margins=dict(zip(AXES, margins, strict=True)),
        inside=min(margins) >= 0,
        advice=None,
    )
    if result["inside"]:
        return result

    # Choose the largest fractional miss. Ties prefer a translation.
    widths = [hi - lo for lo, hi in limits]
    normalized = [margin / width for margin, width in zip(margins, widths, strict=True)]
    axis = min(range(3), key=normalized.__getitem__)
    if prefer_axis is not None and normalized[prefer_axis] < 0 and normalized[prefer_axis] - normalized[axis] <= 0.15:
        axis = prefer_axis
    if axis == 2:
        yaw_move = (pose[2] - sum(limits[2]) / 2 + 180) % 360 - 180
        angle = 5 * round(abs(yaw_move) / 5)
        direction = 1 if yaw_move > 0 else -1
        before = sum(min(0, margin) ** 2 for margin in normalized)

        def turn_score(step):
            dx, dy = turn_shift(pose, direction * step)
            after = (pose[0] + dx, pose[1] + dy, (pose[2] - direction * step + 180) % 360 - 180)
            return sum(
                (min(0, value - lo, hi - value) / (hi - lo)) ** 2 for value, (lo, hi) in zip(after, limits, strict=True)
            )

        # Try the centre first. The axle offset can swing the mouth far out
        # sideways, so try smaller turns before deferring to a translation.
        helpful = next((step for step in range(angle, 0, -5) if turn_score(step) < before), None)
        translation = min(range(2), key=normalized.__getitem__)
        if helpful is not None or margins[translation] >= 0:
            angle = helpful if helpful is not None else angle
            side = "left" if direction > 0 else "right"
            result["advice"] = (
                f"Turn the chair to the {side}, about {angle} deg"
                if angle
                else f"Turn the chair to the {side} a little"
            )
            dx, dy = turn_shift(pose, direction * angle)
            result.update(axis=axis, direction=direction)
            result["turn_shift_m"] = dict(depth=dx, lateral=dy)
            return result
        axis = translation

    # Moving the chair in the positive direction reduces the measured coordinate.
    move = pose[axis] - sum(limits[axis]) / 2
    negative, positive = (("back", "closer"), ("to the right", "to the left"))[axis]
    direction = positive if move > 0 else negative
    cm = abs(move) * 100
    cm = 5 * round(cm / 5) if cm > 20 else round(cm)
    result.update(axis=axis, direction=1 if move > 0 else -1)
    result["advice"] = f"Move the chair {direction}, about {cm} cm" if cm else f"Move the chair {direction} a little"
    return result


def turn_shift(pose, chair_yaw):
    """Change in microwave depth/lateral after a chair turn about its drive axle."""
    theta = radians(-chair_yaw)
    dx, dy = (value - pivot for value, pivot in zip(pose[:2], DRIVE_CENTRE, strict=True))
    return cos(theta) * dx - sin(theta) * dy - dx, sin(theta) * dx + cos(theta) * dy - dy
