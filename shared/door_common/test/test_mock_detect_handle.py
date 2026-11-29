"""door_common.open_door's mock perception swap (`detect_handle(mock=True)`): returns the MOCK_* geometry instead of
reading the wrist camera, within the plausibility gates a real detection is checked against (plan_open's own, run
unchanged either way) -- so a mocked open still exercises the real IK/reach/swing-arc sim gates on the real URDF.

    uv run --no-project --with pytest --with numpy --with scipy python3 -m pytest -q shared/door_common/test
"""

import numpy as np

from door_common import open_door


def test_mock_returns_the_mock_constants_untouched():
    handle, quat, normal, door_z, door_mid, hinge = open_door.detect_handle(mock=True)
    assert np.array_equal(handle, open_door.MOCK_HANDLE)
    assert np.array_equal(quat, open_door.MOCK_HANDLE_QUAT)
    assert np.array_equal(normal, open_door.MOCK_NORMAL)
    assert np.array_equal(door_z, open_door.MOCK_DOOR_Z)
    assert np.array_equal(door_mid, open_door.MOCK_DOOR_MID)
    assert np.array_equal(hinge, open_door.MOCK_HINGE)


def test_mock_result_is_a_copy_not_the_module_constant():
    """A caller mutating the returned arrays (plan_open's math does, in place in a couple of spots) must not
    corrupt MOCK_HANDLE/MOCK_HINGE for the next mock run."""
    handle, _, _, _, _, hinge = open_door.detect_handle(mock=True)
    handle[:] = 0.0
    hinge[:] = 0.0
    assert not np.array_equal(open_door.MOCK_HANDLE, np.zeros(3))
    assert not np.array_equal(open_door.MOCK_HINGE, np.zeros(3))


def test_mock_geometry_passes_the_same_plausibility_gates_a_real_detection_would():
    """PLAUSIBLE_X/Y/Z and HINGE_RADIUS_RANGE: open_task's own refusal gates on a real detect_handle() (not
    re-checked for a mock one -- this just confirms the chosen constants would also pass them for real)."""
    handle = open_door.MOCK_HANDLE
    assert open_door.PLAUSIBLE_X[0] <= handle[0] <= open_door.PLAUSIBLE_X[1]
    assert open_door.PLAUSIBLE_Y[0] <= handle[1] <= open_door.PLAUSIBLE_Y[1]
    assert open_door.PLAUSIBLE_Z[0] <= handle[2] <= open_door.PLAUSIBLE_Z[1]
    door_z = open_door.MOCK_DOOR_Z
    z_range = float(door_z[1] - door_z[0])
    assert door_z[0] <= handle[2] <= door_z[1]
    radius = float(np.linalg.norm(open_door.MOCK_HANDLE[:2] - open_door.MOCK_HINGE[:2]))
    assert open_door.HINGE_RADIUS_RANGE[0] <= radius <= open_door.HINGE_RADIUS_RANGE[1]
    assert z_range > 0  # a door has some height
