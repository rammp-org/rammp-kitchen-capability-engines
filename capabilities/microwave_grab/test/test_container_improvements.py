"""Offline tests for fridge-peering-derived automatic food_container grabbing improvements:

1. Pre-validating in-cavity local legs before calling cuRobo + seed_traj / preferred_joints.
2. Multi-angle circular-brim yaw search (0, -10, +10, -15, +15 deg) with early exit on 0 deg.
3. Kinova Gen3 wrist-singularity guard (|J6| >= 10 deg) with non-blocking fallback.
4. Center-band + centerline-pinned brim front-edge depth selection and 3D front-point agreement.
5. GraspView.watch_arm preserving planner signatures for seed_traj / preferred_joints.
"""

import ast
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[3]
PKG_DIR = Path(__file__).resolve().parents[1] / "microwave_grab"


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def motion(monkeypatch):
    package = ModuleType("take_out_imp_pkg")
    package.__path__ = []
    pm = ModuleType("take_out_imp_pkg.place_motion")
    pm.Refused = type("Refused", (Exception,), {})
    pm.LINE_STEP = 0.004
    pm.LINE_STEP_DEG = 0.5
    pm.SETTLE_AFTER_S = 0.0
    pm.END_TOL, pm.END_TOL_DEG = 0.01, 2.0
    pm.START_TOL_DEG, pm.SUCCESSFUL = 3.0, 0
    pm.dense = lambda qs, step: qs
    pm.pose_lengths = lambda model, qs: [
        float(np.linalg.norm(model.fk(b)[:3, 3] - model.fk(a)[:3, 3])) for a, b in zip(qs[:-1], qs[1:], strict=True)
    ]
    pm.wrap_deg = lambda q: np.degrees((np.asarray(q) + np.pi) % (2.0 * np.pi) - np.pi)
    pm.ready = Mock()
    pm.check_line = lambda *args, **kwargs: None

    capability = ModuleType("capability_engine")
    capability.__path__ = []
    interface = ModuleType("capability_engine.arm")
    interface.HOLD_FIXED = 2
    monkeypatch.setitem(sys.modules, "capability_engine", capability)
    monkeypatch.setitem(sys.modules, "capability_engine.arm", interface)

    arm_api = ModuleType("rammp_arm")
    arm_api.JOINTS = [f"arm_joint_{i}" for i in range(1, 8)]
    arm_source = ROOT / "capability_engine/rammp_arm.py"
    arm_tree = ast.parse(arm_source.read_text())
    unwrap = next(item for item in arm_tree.body if isinstance(item, ast.FunctionDef) and item.name == "_unwrap_from")
    arm_api.__dict__.update(np=np, CONTINUOUS=[0, 2, 4, 6])
    exec(compile(ast.Module(body=[unwrap], type_ignores=[]), "unwrap", "exec"), arm_api.__dict__)

    for name, module in ((package.__name__, package), (pm.__name__, pm), ("rammp_arm", arm_api)):
        monkeypatch.setitem(sys.modules, name, module)
    take = _load_module("take_out_imp_pkg.take_out", PKG_DIR / "take_out.py")
    return take, pm


class _SeededArm:
    """Test stub matching ArmInterface v2.2.0 (plan_to_joints + plan_to_pose with seed_traj & preferred_joints)."""

    def __init__(self, joints_plan=None, pose_plan=None):
        self.joints_calls = []
        self.pose_calls = []
        self._joints_plan = joints_plan
        self._pose_plan = pose_plan

    def plan_to_joints(self, q_goal, start_joints, *, seed_traj=None, deadline=None):
        self.joints_calls.append(
            dict(
                q_goal=np.asarray(q_goal, dtype=float),
                start=np.asarray(start_joints, dtype=float),
                seed_traj=None if seed_traj is None else np.asarray(seed_traj, dtype=float),
            )
        )
        if callable(self._joints_plan):
            return self._joints_plan(q_goal, start_joints, seed_traj=seed_traj)
        if self._joints_plan is not None:
            return self._joints_plan
        qs = np.vstack([start_joints, q_goal])
        return SimpleNamespace(success=True, q=qs, t=np.array([0.0, 1.0]), qd=np.zeros_like(qs), message="OK")

    def plan_to_pose(self, pos, quat, start_joints, hold=0, *, preferred_joints=None, seed_traj=None, deadline=None):
        self.pose_calls.append(
            dict(
                pos=np.asarray(pos, dtype=float),
                quat=np.asarray(quat, dtype=float),
                start=np.asarray(start_joints, dtype=float),
                hold=hold,
                preferred_joints=None if preferred_joints is None else np.asarray(preferred_joints, dtype=float),
                seed_traj=None if seed_traj is None else np.asarray(seed_traj, dtype=float),
            )
        )
        if callable(self._pose_plan):
            return self._pose_plan(pos, quat, start_joints, preferred_joints=preferred_joints, seed_traj=seed_traj)
        if self._pose_plan is not None:
            return self._pose_plan
        end = preferred_joints if preferred_joints is not None else start_joints
        qs = np.vstack([start_joints, end])
        return SimpleNamespace(success=True, q=qs, t=np.array([0.0, 1.0]), qd=np.zeros_like(qs), message="OK")


class _FakeModel:
    def __init__(self, q_pre, *, bad_limits=False):
        self._q_pre = np.asarray(q_pre, dtype=float)
        self._bad_limits = bad_limits
        self.ik_calls = 0

    def ik(self, pos, quat, seed, restarts=10, stay=0.0):
        self.ik_calls += 1
        return self._q_pre.copy() if self._q_pre is not None else None

    def limit_violations(self, q):
        return ["J2 out of range"] if self._bad_limits else []


# -- 1. Seeded pre-validation and homotopy-conserving cuRobo planning ----------------------------------------------


def test_seeded_cavity_rejects_failing_local_legs_before_calling_curobo(motion, monkeypatch):
    take, pm = motion
    q0 = np.zeros(7)
    q_pre = np.array([0.1, -0.2, 0.3, -1.2, 0.2, -0.6, 0.4])
    arm = _SeededArm()
    model = _FakeModel(q_pre)

    def failing_local(m, q, cand, cfg, a):
        raise pm.Refused("Move the chair back, about 5 cm: the withdrawal ends with J4 0.020 rad from its limit")

    monkeypatch.setattr(take, "local_cavity_legs", failing_local)
    cand = dict(pre=np.array([0.6, 0.0, 0.3]), quat=np.array([0.0, 0.0, 0.0, 1.0]))
    cfg = dict(
        straight_insertion=True,
        seed_cavity_approach=True,
        take_approach_speed_scale=0.6,
        take_exit_speed_scale=0.6,
    )
    with pytest.raises(pm.Refused, match="Move the chair back, about 5 cm"):
        take.plan_take_out(arm, model, q0, cand, cfg)
    assert model.ik_calls == 1
    assert arm.joints_calls == []
    assert arm.pose_calls == []


def test_seeded_cavity_happy_path_sends_seed_traj_and_reuses_checked_legs(motion, monkeypatch):
    take, _ = motion
    q0 = np.zeros(7)
    q_pre = np.array([0.2, -0.3, 0.4, -1.1, 0.2, -0.7, 0.3])
    arm = _SeededArm()
    model = _FakeModel(q_pre)
    checked_phases = []
    local_calls = []

    def fake_local(m, q, cand, cfg, a):
        local_calls.append(np.asarray(q, dtype=float))
        return dict(
            line=np.vstack([q, q]),
            lift=np.vstack([q, q]),
            out=np.vstack([q, q]),
            end=(0.0, 0.0),
            insertion_plans=[],
        )

    monkeypatch.setattr(take, "local_cavity_legs", fake_local)
    cand = dict(pre=np.array([0.6, 0.0, 0.3]), quat=np.array([0.0, 0.0, 0.0, 1.0]))
    cfg = dict(
        straight_insertion=True,
        seed_cavity_approach=True,
        take_approach_speed_scale=0.6,
        take_exit_speed_scale=0.6,
        collision_check=lambda phase, qs: checked_phases.append(phase),
    )
    legs = take.plan_take_out(arm, model, q0, cand, cfg)
    assert len(local_calls) == 1  # pre-validated once and reused (not recomputed after plan_to_joints)
    assert len(arm.joints_calls) == 1
    assert arm.pose_calls == []
    seed = arm.joints_calls[0]["seed_traj"]
    assert seed is not None and seed.shape == (take.SEED_STEPS, 7)
    np.testing.assert_allclose(seed[0], q0)
    np.testing.assert_allclose(seed[-1], q_pre)
    assert checked_phases == ["approach"]
    np.testing.assert_allclose(legs["approach"][-1], q_pre)


def test_seeded_cavity_homotopy_refusal_falls_back_to_unseeded_pose_with_preferred_joints(motion, monkeypatch):
    take, _ = motion
    q0 = np.zeros(7)
    q_pre = np.array([0.2, -0.3, 0.4, -1.1, 0.2, -0.7, 0.3])
    q_alt = q_pre + np.array([0.0, 0.0, 0.15, 0.0, 0.0, 0.0, 0.0])  # different branch (> REUSE_TOL_DEG)
    arm = _SeededArm(
        joints_plan=SimpleNamespace(success=False, q=[], message="HOMOTOPY_VIOLATED: straight sheet hits door"),
        pose_plan=SimpleNamespace(
            success=True, q=np.vstack([q0, q_alt]), t=np.array([0.0, 1.5]), qd=np.zeros((2, 7)), message="OK"
        ),
    )
    model = _FakeModel(q_pre)
    local_starts = []

    def fake_local(m, q, cand, cfg, a):
        local_starts.append(np.asarray(q, dtype=float))
        return dict(line=np.vstack([q, q]), lift=np.vstack([q, q]), out=np.vstack([q, q]), end=(0.0, 0.0))

    monkeypatch.setattr(take, "local_cavity_legs", fake_local)
    cand = dict(pre=np.array([0.6, 0.0, 0.3]), quat=np.array([0.0, 0.0, 0.0, 1.0]))
    cfg = dict(
        straight_insertion=True,
        seed_cavity_approach=True,
        take_approach_speed_scale=0.6,
        take_exit_speed_scale=0.6,
    )
    legs = take.plan_take_out(arm, model, q0, cand, cfg)
    assert len(arm.joints_calls) == 1
    assert len(arm.pose_calls) == 1
    # Must drop the colliding seed_traj on HOMOTOPY_VIOLATED while keeping preferred_joints=q_pre
    assert arm.pose_calls[0]["seed_traj"] is None
    np.testing.assert_allclose(arm.pose_calls[0]["preferred_joints"], q_pre)
    # Because cuRobo returned q_alt != q_pre, local legs must be re-validated from q_alt
    assert len(local_starts) == 2
    np.testing.assert_allclose(local_starts[-1], q_alt)
    np.testing.assert_allclose(legs["approach"][-1], q_alt)


def test_seeded_cavity_never_falls_back_to_unchecked_local_ik_when_curobo_refuses(motion, monkeypatch):
    take, pm = motion
    q0 = np.zeros(7)
    q_pre = np.array([0.2, -0.3, 0.4, -1.1, 0.2, -0.7, 0.3])
    arm = _SeededArm(
        joints_plan=SimpleNamespace(success=False, q=[], message="GOAL_IN_COLLISION"),
        pose_plan=SimpleNamespace(success=False, q=[], message="IK_FAIL"),
    )
    model = _FakeModel(q_pre)
    monkeypatch.setattr(
        take,
        "local_cavity_legs",
        lambda m, q, c, cfg, a: dict(line=[q], lift=[q], out=[q]),
    )
    cand = dict(pre=np.array([0.6, 0.0, 0.3]), quat=np.array([0.0, 0.0, 0.0, 1.0]))
    cfg = dict(
        straight_insertion=True,
        seed_cavity_approach=True,
        take_approach_speed_scale=0.6,
        take_exit_speed_scale=0.6,
    )
    with pytest.raises(pm.Refused, match="IK_FAIL"):
        take.plan_take_out(arm, model, q0, cand, cfg)


def test_seeded_cavity_drops_seed_traj_when_interior_knot_violates_limits(motion, monkeypatch):
    take, _ = motion
    q0 = np.zeros(7)
    q_pre = np.array([0.2, -0.3, 0.4, -1.1, 0.2, -0.7, 0.3])
    arm = _SeededArm()
    model = _FakeModel(q_pre, bad_limits=True)
    monkeypatch.setattr(
        take,
        "local_cavity_legs",
        lambda m, q, c, cfg, a: dict(line=[q], lift=[q], out=[q]),
    )
    cand = dict(pre=np.array([0.6, 0.0, 0.3]), quat=np.array([0.0, 0.0, 0.0, 1.0]))
    cfg = dict(
        straight_insertion=True,
        seed_cavity_approach=True,
        take_approach_speed_scale=0.6,
        take_exit_speed_scale=0.6,
    )
    take.plan_take_out(arm, model, q0, cand, cfg)
    assert len(arm.joints_calls) == 1
    assert arm.joints_calls[0]["seed_traj"] is None


def test_grasp_view_watch_arm_preserves_seeded_planner_signature(motion, monkeypatch):
    take, _ = motion
    spec = importlib.util.spec_from_file_location("grasp_view_sig_test", PKG_DIR / "grasp_view.py")
    view_mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "grasp_view_sig_test", view_mod)
    spec.loader.exec_module(view_mod)
    arm = _SeededArm()
    gv = view_mod.GraspView.__new__(view_mod.GraspView)
    gv._unwatch = []
    gv._lock = view_mod.threading.Lock()
    gv._legs = []
    gv._trying = None
    gv._clock = lambda: 0.0
    gv._oops = lambda *a: None
    gv.watch_arm(arm, fk=lambda q: np.zeros((len(q), 3)))
    try:
        assert take._accepts_kwarg(arm.plan_to_joints, "seed_traj")
        assert take._accepts_kwarg(arm.plan_to_pose, "seed_traj")
        assert take._accepts_kwarg(arm.plan_to_pose, "preferred_joints")
        take.plan_to_joints_seeded(arm, np.ones(7), np.zeros(7), seed_traj=np.zeros((4, 7)))
        assert arm.joints_calls[0]["seed_traj"] is not None
    finally:
        gv.unwatch_arm()


# -- 2. Multi-angle circular-brim yaw search & wrist-singularity guard --------------------------------------------


def test_rotated_brim_candidate_orbits_circular_brim_center(motion):
    take, _ = motion
    # Tool pointing along +x, fingers vertical
    T0 = np.eye(4)
    T0[:3, :3] = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    model = SimpleNamespace(fk=lambda q: T0)
    q0 = np.zeros(7)
    brim_front = np.array([0.85, -0.10, 0.32])
    r = take.DEFAULT_BRIM_RADIUS_M
    depth = -0.025
    base = take.grasp_pose(model, q0, brim_front, 0.25, depth, 0.0, pitch_deg=16.0, heading=[1.0, 0.0, 0.0])
    rot = take.rotated_brim_candidate(model, q0, base, -15.0, depth, pitch_deg=16.0, brim_radius=r)

    # Reconstruct brim center from both candidates: must be identical
    c_base = (base["target"] - depth * base["heading"]) + r * base["heading"]
    c_rot = (rot["target"] - depth * rot["heading"]) + r * rot["heading"]
    np.testing.assert_allclose(c_rot, c_base, atol=1e-9)
    assert rot["target"][2] == pytest.approx(base["target"][2], abs=1e-9)
    angle_deg = float(np.degrees(np.arctan2(rot["heading"][1], rot["heading"][0])))
    assert angle_deg == pytest.approx(-15.0, abs=1e-6)
    assert rot["yaw_offset_deg"] == pytest.approx(-15.0)


def test_cavity_search_falls_back_to_angled_yaw_when_straight_fails(motion, monkeypatch):
    take, pm = motion
    seen = []

    def fake_plan(arm, model, q0, cand, cfg):
        dyaw = cand.get("yaw_offset_deg", 0.0)
        seen.append((dyaw, cand["reach_m"]))
        if dyaw == 0.0:
            raise pm.Refused("withdrawal: open_door clearance 1.2 mm below 5.0 mm")
        q_ok = np.array([[0.0, 0.0, 0.0, -1.2, 0.0, -0.5, 0.0]])  # |J6| = 28.6 deg
        return dict(line=q_ok, lift=q_ok, out=q_ok)

    monkeypatch.setattr(take, "plan_take_out", fake_plan)
    base_cand = dict(target=np.array([0.85, -0.10, 0.30]), heading=np.array([1.0, 0.0, 0.0]))

    def for_yaw(dyaw):
        h = Rotation.from_rotvec([0.0, 0.0, np.radians(dyaw)]).apply(base_cand["heading"])
        return dict(target=base_cand["target"].copy(), heading=h, yaw_offset_deg=dyaw), 0.24, 0.16

    cfg = dict(reach_in=0.30, impedance_in=0.0, cavity_min_wrist_deg=10.0)
    selected, _ = take.plan_cavity_take_out(
        Mock(),
        Mock(),
        np.zeros(7),
        base_cand,
        cfg,
        0.24,
        Mock(),
        Mock(),
        mouth_reach=0.15,
        yaw_offsets_deg=(0.0, -10.0, 10.0),
        for_yaw=for_yaw,
    )
    assert selected["yaw_offset_deg"] == -10.0
    assert seen[0][0] == 0.0  # straight-on tried first
    assert seen[-1] == (-10.0, 0.16)  # angled candidate accepted immediately


def test_cavity_search_skips_near_singular_wrist_when_clean_yaw_exists_and_falls_back_if_none(motion, monkeypatch):
    take, _ = motion
    base_cand = dict(target=np.array([0.85, -0.10, 0.30]), heading=np.array([1.0, 0.0, 0.0]))

    def for_yaw(dyaw):
        h = Rotation.from_rotvec([0.0, 0.0, np.radians(dyaw)]).apply(base_cand["heading"])
        return dict(target=base_cand["target"].copy(), heading=h, yaw_offset_deg=dyaw), 0.24, None

    # Case A: 0 deg has |J6| = 3 deg (singular), -10 deg has |J6| = 22 deg (clean) -> picks -10 deg
    def plan_clean_at_minus10(arm, model, q0, cand, cfg):
        j6 = np.radians(22.0) if cand.get("yaw_offset_deg", 0.0) == -10.0 else np.radians(3.0)
        q = np.array([[0.0, 0.0, 0.0, -1.2, 0.0, j6, 0.0]])
        return dict(line=q, lift=q, out=q)

    monkeypatch.setattr(take, "plan_take_out", plan_clean_at_minus10)
    cfg = dict(reach_in=0.25, impedance_in=0.0, cavity_min_wrist_deg=10.0)
    selected, _ = take.plan_cavity_take_out(
        Mock(),
        Mock(),
        np.zeros(7),
        base_cand,
        cfg,
        0.24,
        Mock(),
        Mock(),
        yaw_offsets_deg=(0.0, -10.0),
        for_yaw=for_yaw,
    )
    assert selected["yaw_offset_deg"] == -10.0

    # Case B: all routes below 10 deg -> still succeeds, picking highest |J6| (7 deg over 2 deg)
    def plan_all_low(arm, model, q0, cand, cfg):
        j6 = np.radians(7.0) if cand.get("yaw_offset_deg", 0.0) == 10.0 else np.radians(2.0)
        q = np.array([[0.0, 0.0, 0.0, -1.2, 0.0, j6, 0.0]])
        return dict(line=q, lift=q, out=q)

    monkeypatch.setattr(take, "plan_take_out", plan_all_low)
    selected, _ = take.plan_cavity_take_out(
        Mock(),
        Mock(),
        np.zeros(7),
        base_cand,
        cfg,
        0.24,
        Mock(),
        Mock(),
        yaw_offsets_deg=(0.0, 10.0),
        for_yaw=for_yaw,
    )
    assert selected["yaw_offset_deg"] == 10.0


# -- 3. Center-band + centerline pinning & 3D front-edge agreement (rim_detection.py) -----------------------------


def _ring(size=80, r_in=16, r_out=32):
    yy, xx = np.mgrid[0:size, 0:size]
    d = np.hypot(yy - size / 2, xx - size / 2)
    return (d <= r_out) & (d >= r_in)


@pytest.mark.parametrize("rolled", [False, True])
def test_brim_center_band_and_centerline_ignore_side_specular_glare(rolled):
    det = _load_module("rim_det_imp_test", PKG_DIR / "rim_detection.py")
    mask = _ring()
    depth = np.full(mask.shape, 0.65, dtype=np.float32)
    # Build camera pose T_arm_cam: camera +z forward (+x in arm_mount).
    # Upright (rolled=False): cam -y is +z (arm up) -> T[2, 1] = -1 -> turns = 0 (horizontal axis = cols x).
    # 90-deg rolled (rolled=True): cam +x is +z (arm up) -> T[2, 0] = +1 -> turns = 1 (horizontal axis = rows y).
    T = np.eye(4)
    if rolled:
        T[:3, :3] = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
        # Put false specular closer patch on the side edge along the upright horizontal axis (rows < 22)
        depth[:22, :] = 0.50
    else:
        T[:3, :3] = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
        # Put false specular closer patch on the left edge along the upright horizontal axis (cols < 22)
        depth[:, :22] = 0.50
    K = np.array([[500.0, 0.0, 40.0], [0.0, 500.0, 40.0], [0.0, 0.0, 1.0]])
    pt, info = det.container_point(depth, mask, K, T, center_band=det.BRIM_CENTER_BAND)
    assert info["center_band"] is True
    # Must take the 0.65 m center depth (ignoring the 0.50 m side glare) and stay on centerline y = 0
    assert pt[0] == pytest.approx(0.65, abs=1e-3)
    assert abs(pt[1]) < 1e-3


def test_brim_front_edge_dropout_rejected_even_when_whole_ring_height_agrees():
    det = _load_module("rim_det_dropout_test", PKG_DIR / "rim_detection.py")
    mask = _ring()
    # Camera looking forward (+x), upright: whole ring sits at 0.60 m, so brim_height agrees across all frames.
    # Frame 1 has a front-edge stereo dropout patch (0.48 m in the central band, 12 cm closer than normal 0.60 m)
    # that leaves the whole-ring median height unchanged (~0.0 m z) while shifting the front-edge 3D point by 12 cm!
    T = np.eye(4)
    T[:3, :3] = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    K = np.array([[500.0, 0.0, 40.0], [0.0, 500.0, 40.0], [0.0, 0.0, 1.0]])

    def make_depth(front_depth):
        d = np.full(mask.shape, 0.60, dtype=np.float32)
        d[56:68, 32:48] = front_depth  # small central-band front lip patch (~120 px << 2400 ring px)
        return d

    frames = [make_depth(0.60), make_depth(0.48), make_depth(0.60), make_depth(0.60), make_depth(0.60)]
    shots = iter(dict(container=mask, depth_m=d, depth_msg=None, pose=T) for d in frames)
    cam = SimpleNamespace(detector="brim_yolo", shot=lambda *a: (next(shots), None), K=lambda: K, _pose=lambda m: T)
    res = det.detect_container(cam, "c", 0.5, 3, 0.85, 5, lambda *_: None, lambda: None)
    assert any(k.startswith("brim front points disagree") for k in res["rejected"])
    assert res["point"][0] == pytest.approx(0.60, abs=1e-3)
    assert res["attempts"] == 5


def test_pregrasp_ik_uses_zero_stay_and_recovers_microwave_top_with_ceiling_slack(motion, monkeypatch):
    take, pm = motion
    assert take.SEED_IK_STAY == 0.0
    stays = []

    class _TrackModel(_FakeModel):
        def ik(self, pos, quat, seed, restarts=10, stay=0.0):
            stays.append(stay)
            return super().ik(pos, quat, seed, restarts=restarts, stay=stay)

    q_pre = np.array([0.2, -0.3, 0.4, -1.1, 0.2, -0.7, 0.3])
    model = _TrackModel(q_pre)
    arm = _SeededArm()
    monkeypatch.setattr(take, "local_cavity_legs", lambda m, q, c, cfg, a: dict(line=[q], lift=[q], out=[q]))
    cand = dict(pre=np.array([0.6, 0.0, 0.3]), quat=np.array([0.0, 0.0, 0.0, 1.0]))
    cfg = dict(
        straight_insertion=True, seed_cavity_approach=True, take_approach_speed_scale=0.6, take_exit_speed_scale=0.6
    )
    take.plan_take_out(arm, model, np.zeros(7), cand, cfg)
    assert stays == [0.0]

    # When lift grazes microwave_top, plan_cavity_take_out retries lowered within ceiling_z_slack_m
    tried_z = []

    def plan_top_sensitive(arm, model, q0, c, cfg):
        z = float(c["target"][2])
        tried_z.append(z)
        if z > 0.309:
            raise pm.Refused("lift: arm_robotiq_85_left_finger_link vs microwave_top clearance 4.90 mm below 5.00 mm")
        q = np.array([[0.0, 0.0, 0.0, -1.2, 0.0, -0.5, 0.0]])
        return dict(line=q, lift=q, out=q)

    monkeypatch.setattr(take, "plan_take_out", plan_top_sensitive)
    base = dict(target=np.array([0.85, -0.10, 0.313]), heading=np.array([1.0, 0.0, 0.0]), ceiling_z_slack_m=0.0062)
    selected, _ = take.plan_cavity_take_out(
        Mock(), Mock(), np.zeros(7), base, dict(reach_in=0.25, impedance_in=0.0), 0.24, Mock(), Mock()
    )
    assert tried_z == pytest.approx([0.313, 0.307], abs=1e-4)
    assert selected["ceiling_shift_m"] == pytest.approx(-0.006)
    assert selected["target"][2] == pytest.approx(0.307)
