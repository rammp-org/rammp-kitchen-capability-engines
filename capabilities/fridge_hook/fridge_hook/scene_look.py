"""look_from_scene: the look pose from where the scene camera sees the handle, instead of fixed joints.

The wrist camera is put LOOK_STANDOFF_M out from the handle and LOOK_HEIGHT_M above it, aimed at it with the image
level, so the wrist look sees the handle from the same place wherever the wheelchair is parked. Straight out along the
arm's -x, not along the door normal: the scene camera's handle position agreed with the wrist look to 1.5 cm on the 25
recorded looks of 2026-11-30, its door yaw read 0 to 8.5 deg on the same door.

The pose becomes a joint goal by the local IK continued from the reference look joints (start_joints_deg), accepted
only with every joint within LOOK_MAX_JOINT_DEG of them: the arm keeps the reference configuration, and the driver's
joint goal plans to exactly these joints or fails (a pose goal may end mirrored).
"""

import numpy as np
from scipy.spatial.transform import Rotation as R

from fridge_hook._door import open_door as shared

LOOK_STANDOFF_M = 0.45  # the node's look_standoff_m
LOOK_HEIGHT_M = 0.20  # the node's look_height_m
# how far each joint (J1..J7, deg) may be from the reference look joints; a mirrored arm is 90 deg or more off on
# several
LOOK_MAX_JOINT_DEG = (40.0, 30.0, 40.0, 30.0, 40.0, 30.0, 40.0)
UP = np.array([0.0, 0.0, 1.0])


def scene_handle():
    """The handle (arm_mount) from two looks of the camera set (door_common's detect_handle) that agree on where it
    is; their door normals are not compared (see above)."""
    agree, shared.NORMAL_AGREE_DEG = shared.NORMAL_AGREE_DEG, None
    try:
        return shared.detect_handle()[0]
    finally:
        shared.NORMAL_AGREE_DEG = agree


def camera_pose(handle, standoff_m=LOOK_STANDOFF_M, height_m=LOOK_HEIGHT_M):
    """4x4 arm_mount <- wrist camera optical frame (z forward, x right, y down) for the look at `handle`."""
    handle = np.asarray(handle, float)
    eye = handle + [-standoff_m, 0.0, height_m]
    z = (handle - eye) / np.linalg.norm(handle - eye)
    x = np.cross(z, UP)
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    T[:3, 3] = eye
    return T


def pose_matrix(pose):
    """4x4 of a 7-vector pose (position, quaternion xyzw)."""
    T = np.eye(4)
    T[:3, :3] = R.from_quat(pose[3:7]).as_matrix()
    T[:3, 3] = pose[:3]
    return T


def look_joints(chain, handle, tool_T_cam, reference, standoff_m=LOOK_STANDOFF_M, height_m=LOOK_HEIGHT_M):
    """The joints that put the wrist camera at camera_pose(handle), continued from the `reference` joints (rad).
    `tool_T_cam`: 4x4 tool <- wrist camera optical. Returns (joints, ""), or (None, why) when the local IK finds none
    or a joint would be further than LOOK_MAX_JOINT_DEG from the reference."""
    tool = camera_pose(handle, standoff_m, height_m) @ np.linalg.inv(tool_T_cam)
    q, why = chain.ik(tool[:3, 3], R.from_matrix(tool[:3, :3]).as_quat(), reference)
    if q is None:
        return None, why
    off = np.degrees(np.abs((q - np.asarray(reference, float) + np.pi) % (2 * np.pi) - np.pi))
    over = off > LOOK_MAX_JOINT_DEG
    if over.any():
        k = int(np.argmax(over))
        limit = LOOK_MAX_JOINT_DEG[k]
        return None, f"J{k + 1} would be {off[k]:.0f} deg from the reference look pose (limit {limit:g})"
    return q, ""
