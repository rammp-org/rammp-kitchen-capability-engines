"""Going to the place map's start before its plans run (node._go_to_map_start, _way_to_map_start): when the arm goes,
what it is sent, and what is refused before it moves. The methods are loaded through `ast` (node.py imports ROS at
module level); the model, the path checks and cuRobo are fakes.

python3 -m pytest -q capabilities/place_container/test/test_map_start.py
"""

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from place_container import place_map

NODE = Path(__file__).resolve().parents[1] / "place_container" / "node.py"
METHODS = {"_go_to_map_start", "_way_to_map_start"}
HOLD_LEVEL = "level"
TABLE_Z = 0.2
START = np.radians([30.0, -118.0, -179.0, -127.0, 2.0, -65.0, -14.0])


class Refused(Exception):
    pass


def unwrap(q0, knots):
    out, prev = [], np.asarray(q0, float)
    for k in knots:
        d = np.asarray(k, float) - prev
        d[[0, 2, 4, 6]] = (d[[0, 2, 4, 6]] + np.pi) % (2 * np.pi) - np.pi
        prev = prev + d
        out.append(prev.copy())
    return out


class Model:
    """The tool's x falls from `x` to 0.21 as joint 2 goes to the start's; the hand points forward, 10 deg down."""

    def __init__(self, x=0.69):
        self.x = x

    def fk(self, q):
        share = np.clip((q[1] - START[1]) / np.radians(100.0), 0.0, 1.0)
        T = np.eye(4)
        z = Rotation.from_euler("y", 100.0, degrees=True).as_matrix()
        T[:3, :3] = z
        T[:3, 3] = [0.21 + share * (self.x - 0.21), 0.0, 0.43]
        return T


@pytest.fixture
def make():
    def build(q=None, bottom=0.037, x=0.69, curobo=True, joints=True, ends=None, code=0):
        q = START + np.radians([0, 100, 0, 0, 0, 100, 0]) if q is None else np.asarray(q, float)
        seen = SimpleNamespace(planned=[], to_joints=[], sent=[], logs=[], phases=[])
        model = Model(x)

        def plan_to_pose(pos, quat, start, hold):
            seen.planned.append(SimpleNamespace(pos=np.asarray(pos), quat=quat, start=start, hold=hold))
            end = unwrap(q, [START if ends is None else ends])[0]  # the short way round
            qs = [q + (end - q) * s for s in np.linspace(0, 1, 11)]
            return SimpleNamespace(
                success=curobo, message="no IK solution", q=qs, t=np.linspace(0, 2, 11), qd=np.ones((11, 7))
            )

        def execute(names, points, path_tolerance=None):
            seen.sent.append(points)
            return SimpleNamespace(error_code=code, error_string="path tolerance")

        def plan_to_joints(goal, start):
            seen.to_joints.append(SimpleNamespace(goal=np.asarray(goal), start=np.asarray(start)))
            qs = [start + (np.asarray(goal) - start) * s for s in np.linspace(0, 1, 6)]
            return SimpleNamespace(
                success=joints, message="start in collision", q=qs, t=np.linspace(0, 1, 6), qd=np.ones((6, 7))
            )

        tree = ast.parse(NODE.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Capability")
        cls.bases = []
        cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in METHODS]
        numbers = [n for n in tree.body if isinstance(n, ast.Assign) and "LOW_REACH_M" in ast.dump(n.targets[0])]
        scope = dict(
            np=np,
            Rotation=Rotation,
            HOLD_LEVEL=HOLD_LEVEL,
            SUCCESSFUL=0,
            _unwrap_from=unwrap,
            place_map=place_map,
            rammp_arm=SimpleNamespace(JOINTS=list(range(7)), PATH_TOL_RAD=0.15),
            plan=SimpleNamespace(
                Refused=Refused,
                wrap=lambda a: (a + np.pi) % (2 * np.pi) - np.pi,
                explain_failure=lambda text, names: text,
            ),
            level_path=SimpleNamespace(
                MIN_BOTTOM_ABOVE_TABLE=0.10,
                up_in_tool=lambda R: R.T @ np.array([0.0, 0.0, 1.0]),
                tilt_from=lambda R, up: float(np.degrees(np.arccos(np.clip((R @ up)[2], -1.0, 1.0)))),
                bottom_z=lambda model, q: TABLE_Z + bottom,
                turned_to=lambda R, heading: R,
            ),
        )
        exec(compile(ast.Module(body=[*numbers, cls], type_ignores=[]), str(NODE), "exec"), scope)
        node = scope["Capability"]()
        node.cfg = dict(place_map_lineup_deg=3.0, place_map_start_speed=0.3, go_to_speed_scale=0.6)
        node.arm = SimpleNamespace(
            raw_joints=lambda: q,
            plan_to_pose=plan_to_pose,
            plan_to_joints=plan_to_joints,
            execute_joint_trajectory=execute,
        )
        node._place_map = lambda: SimpleNamespace(
            q0=START, start_off_deg=lambda a: float(np.degrees(np.max(np.abs(scope["plan"].wrap(a - START)))))
        )
        node._ready = lambda: None
        ctx = SimpleNamespace(checkpoint=lambda: None, progress=lambda phase, pct: seen.phases.append(phase))

        def run(execute=True):
            node._go_to_map_start(model, TABLE_Z, execute, ctx, seen.logs.append)

        return run, seen, q

    return build


def test_an_arm_at_the_maps_start_stays_there(make):
    run, seen, _ = make(q=START + np.radians(2.0))
    run()
    assert not seen.planned and not seen.sent and not seen.phases


def test_an_arm_anywhere_else_goes_there_level_in_one_motion(make):
    run, seen, q = make(ends=START + np.radians([5.0, 0, 0, 0, 0, 0, 0]))  # cuRobo's end: 5 deg off the joints
    run()
    (asked,) = seen.planned
    assert asked.hold == HOLD_LEVEL and asked.pos == pytest.approx([0.21, 0.0, 0.43])
    (last,) = seen.to_joints
    np.testing.assert_allclose(last.start, START + np.radians([5.0, 0, 0, 0, 0, 0, 0]))  # on from the level move's end
    (points,) = seen.sent
    t, qs = np.array([p[0] for p in points]), np.array([p[1] for p in points])
    np.testing.assert_allclose(qs[0], q)
    np.testing.assert_allclose(qs[-1], START)  # to the map's own joints
    assert (np.diff(t) > 0).all() and t[10] == pytest.approx(2 / 0.3)  # at 0.3 of cuRobo's speed
    assert points[5][2][0] == pytest.approx(0.3)
    assert seen.phases == ["to_start"]


@pytest.mark.parametrize("setup, why", [(dict(curobo=False), "no IK solution"), (dict(joints=False), "start in coll")])
def test_no_way_there_is_not_refused_the_spot_is_planned_from_where_the_arm_is(make, setup, why):
    run, seen, _ = make(**setup)
    run()  # _place then plans the spot, as ever
    assert not seen.sent and any(why in line and "planned from where the arm is" in line for line in seen.logs)


def test_a_container_that_may_be_in_the_microwave_is_refused_before_anything_moves(make):
    run, seen, _ = make(x=0.9, bottom=0.02)
    with pytest.raises(Refused, match="can't get to the place's starting position.*inside the microwave.*nothing mov"):
        run()
    assert not seen.sent and not seen.planned


def test_a_hand_high_over_the_table_may_be_far_out(make):
    run, seen, _ = make(x=0.9, bottom=0.12)  # stopped in the middle of a carry
    run()
    assert len(seen.sent) == 1


@pytest.mark.parametrize("ends", [[0, 0, 0, 0, 0, 26.0, 0], [40.0, -4.0, 51.0, -14.0, -28.0, 7.0, 51.0]])
def test_however_the_level_move_ends_the_arm_goes_on_to_the_maps_joints(make, ends):
    run, seen, _ = make(ends=START + np.radians(ends))  # the second: 2026-12-10, the container 22 deg off the map's
    run()
    assert seen.planned[0].hold == HOLD_LEVEL
    np.testing.assert_allclose(seen.sent[0][-1][1], START)
    assert (np.diff([p[0] for p in seen.sent[0]]) > 0).all()  # one motion


def test_a_hand_already_at_the_starts_pose_goes_straight_to_its_joints(make):
    q = START + np.radians([0, 0, 0, 0, 0, 26.0, 0])  # left there, pitched another way, by a place that did not plan
    run, seen, _ = make(q=q)
    run()
    assert not seen.planned
    np.testing.assert_allclose(seen.sent[0][0][1], q)
    np.testing.assert_allclose(seen.sent[0][-1][1], START)


def test_a_joint_that_reads_a_turn_away_goes_the_short_way(make):
    q = START + np.radians([0, 100, 350.0, 0, 0, 0, 0])  # J3 reads 171 deg; the map's start, -179
    run, seen, _ = make(q=q, ends=START)
    run()
    qs = np.array([p[1] for p in seen.sent[0]])
    assert np.degrees(qs[-1][2] - q[2]) == pytest.approx(10.0)
    assert np.degrees(np.abs(np.diff(qs, axis=0))).max() < 20


def test_a_motion_that_fails_says_it_stopped(make):
    run, seen, _ = make(code=-4)
    with pytest.raises(Refused, match="^STOPPED on the way to the place's starting position, nothing let go"):
        run()


def test_a_dry_run_moves_nothing(make):
    run, seen, _ = make()
    run(execute=False)
    assert seen.planned and seen.to_joints and not seen.sent
