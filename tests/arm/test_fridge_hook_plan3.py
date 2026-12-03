"""The planning-speed options: the swing's door checks sent a stretch to a request
(open_swing_checks), a fresh start frame and the planner's own poll period -- on FakeCurobo."""

import numpy as np
from fridge_hook import planning
from fridge_hook_fake import FakeCurobo, fridge  # noqa: F401 -- fridge: the fixture


def _box(name, x=1.0):
    return {
        "name": name,
        "position": [x, 0.0, 0.0],
        "rpy_deg": [0.0, 0.0, 0.0],
        "dims": [0.1, 0.1, 0.1],
    }


def _swing_like_goal(arm):
    """A through leg of six poses checked against two worlds, three poses each, every pose with a
    (label, world) pair of its own -- as side_grasp.swing_worlds gives the hook's and the side
    grasp's swing."""
    p, quat = arm.fk.pose(arm.q)
    first, second = [_box("a", 5.0)], [_box("b", 6.0)]
    poses = [(p + [0.01 * (k + 1), 0, 0], quat) for k in range(6)]
    worlds = [("first", first) for _ in range(3)] + [("second", second) for _ in range(3)]
    return planning.through(poses, "swing", [], segment_worlds=worlds), (p, quat)


def _checked(arm, planner, monkeypatch, mode):
    """Plan the swing-like leg with SEGMENT_CHECKS `mode`. Returns (the segment-check requests,
    [(world's box name, the leg's states as bytes)] of every leg of them, the leg's poses)."""
    monkeypatch.setattr(planning, "SEGMENT_CHECKS", mode)
    goal, (p, quat) = _swing_like_goal(arm)
    states, requests = [], 0
    blend = arm.blend

    def recording(legs, radii, **kw):
        nonlocal requests
        legs = list(legs)
        world = arm.worlds[-1]
        if world:  # a segment check (the whole leg is checked against the empty world first)
            requests += 1
            assert list(radii) == [0.0] * (len(legs) - 1)  # a stop at every pose
            states.extend((world[0]["name"], np.asarray(leg.q).tobytes()) for leg in legs)
        return blend(legs, radii, **kw)

    monkeypatch.setattr(arm, "blend", recording)
    motion, why = planner.motion([goal], arm.q)
    assert motion is not None, why
    monkeypatch.setattr(arm, "blend", blend)
    return requests, states, len(goal.through)


def test_a_stretch_of_the_swing_is_one_request_with_the_same_states_against_the_same_worlds(
    fridge, monkeypatch
):
    arm, planner, _ = fridge
    per_pose, states_pose, poses = _checked(arm, planner, monkeypatch, "pose")
    fresh = planning.Planner(arm, planner.world, arm.fk)  # nothing remembered from the first plan
    per_stretch, states_stretch, _ = _checked(arm, fresh, monkeypatch, "stretch")
    assert per_pose == poses and per_stretch == 2  # a request a pose; a request a world
    # the way to every pose is still checked as its own trajectory, state for state, against the
    # world of its stretch
    assert len(states_pose) == poses and states_stretch == states_pose
    assert [name for name, _ in states_stretch] == ["a"] * (poses // 2) + ["b"] * (poses // 2)


def test_a_stretch_request_that_cuRobo_refuses_refuses_the_leg(fridge, monkeypatch):
    arm, planner, _ = fridge
    monkeypatch.setattr(planning, "SEGMENT_CHECKS", "stretch")
    goal, _ = _swing_like_goal(arm)
    blend = arm.blend

    def refuse_second(legs, radii, **kw):
        if arm.worlds[-1] and arm.worlds[-1][0]["name"] == "b":
            return type(blend(legs, radii, **kw))(False, "MotionGenStatus.COLLISION: b")
        return blend(legs, radii, **kw)

    monkeypatch.setattr(arm, "blend", refuse_second)
    motion, why = planner.motion([goal], arm.q)
    assert motion is None and "against second" in why


def test_a_fresh_start_frame_drops_the_frame_kept_from_the_action_before(tmp_path, monkeypatch):
    from fridge_hook import motion

    calls = []

    class Camera:
        def require_frames_after_now(self):
            calls.append("fresh")

    class Log:
        dir = tmp_path

        def __init__(self, *args):
            pass

        def frame(self, tag, timeout_s=None):
            calls.append(tag)

        def event(self, *args, **kwargs):
            pass

        def close(self, ok):
            pass

    monkeypatch.setattr(motion, "RunLog", Log)
    monkeypatch.setattr(motion.dc, "camera", lambda: Camera())
    assert motion.logged_run("open", None, {}, 1.0, lambda: True)
    assert calls == ["open_start", "open_end"]  # as before: whatever frame the camera holds
    calls.clear()
    monkeypatch.setattr(motion, "FRESH_START_FRAME", True)
    assert motion.logged_run("open", None, {}, 1.0, lambda: True)
    assert calls == ["fresh", "open_start", "open_end"]


def test_a_wait_for_the_planner_polls_at_its_own_period(monkeypatch):
    from capability_engine import arm

    slept = []
    monkeypatch.setattr(arm.time, "sleep", slept.append)
    ready = iter([False, False, True])
    assert arm.wait_until(lambda: next(ready), 1.0, poll_s=0.002)
    assert slept == [0.002, 0.002]
    slept.clear()
    ready = iter([False, True])
    assert arm.wait_until(lambda: next(ready), 1.0)  # every other wait: POLL_S, as before
    assert slept == [arm.POLL_S] and arm.PLANNER_POLL_S is None


def test_the_light_pulls_first_pose_is_checked_against_the_door_where_that_pull_starts(monkeypatch):
    from fridge_hook import side_grasp

    monkeypatch.setattr(side_grasp, "hold_world", lambda _, degs: list(degs))
    worlds = side_grasp.swing_worlds(None, [10.0, 12.0, 14.0, 16.0], start_deg=8.0)
    # only the first world moves
    assert [boxes for _, boxes in worlds] == [[8.0], [10.0], [10.0], [10.0]]
    assert worlds[0][1] is not worlds[1][1]
    assert worlds[1][1] is worlds[3][1]
    # a swing from the closed door: as before
    before = side_grasp.swing_worlds(None, [10.0, 12.0, 14.0, 16.0])
    assert [boxes for _, boxes in before] == [[0.0], [10.0], [10.0], [10.0]]
