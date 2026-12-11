"""Unit tests for clipped-mask backoff, fast local pre-grasp IK, and continuous approach YOLO."""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
from fridge_peering_mode import pre_grasp
from fridge_peering_mode.strategies import WristFrame
from fridge_peering_mode.strategies import _backoff as bk
from fridge_peering_mode.strategies import container as cs
from scipy.spatial.transform import Rotation


def _mini_urdf() -> str:
    """Minimal 7-DOF Kinova-like URDF for fast offline FK/IK testing."""
    return """<robot name="test_arm">
  <link name="arm_mount"/>
  <link name="arm_base_link"/>
  <link name="arm_shoulder_link"/>
  <link name="arm_half_arm_1_link"/>
  <link name="arm_half_arm_2_link"/>
  <link name="arm_forearm_link"/>
  <link name="arm_spherical_wrist_1_link"/>
  <link name="arm_spherical_wrist_2_link"/>
  <link name="arm_bracelet_link"/>
  <link name="arm_end_effector_link"/>
  <link name="arm_tool_frame"/>
  <link name="arm_robotiq_85_base_link"/>
  <link name="arm_robotiq_85_left_knuckle_link"/>
  <link name="arm_robotiq_85_right_knuckle_link"/>
  <link name="arm_robotiq_85_left_inner_knuckle_link"/>
  <link name="arm_robotiq_85_right_inner_knuckle_link"/>
  <link name="arm_robotiq_85_left_finger_link"/>
  <link name="arm_robotiq_85_left_finger_tip_link"/>
  <link name="arm_robotiq_85_right_finger_link"/>
  <link name="arm_robotiq_85_right_finger_tip_link"/>
  <joint name="arm_base_joint" type="fixed">
    <parent link="arm_mount"/><child link="arm_base_link"/><origin xyz="0 0 0" rpy="0 0 0"/>
  </joint>
  <joint name="arm_joint_1" type="continuous">
    <parent link="arm_base_link"/><child link="arm_shoulder_link"/>
    <origin xyz="0 0 0.16" rpy="3.1416 0 0"/><axis xyz="0 0 1"/>
  </joint>
  <joint name="arm_joint_2" type="revolute">
    <parent link="arm_shoulder_link"/><child link="arm_half_arm_1_link"/>
    <origin xyz="0 0.005 -0.13" rpy="1.5708 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-2.24" upper="2.24" effort="39" velocity="1.4"/>
  </joint>
  <joint name="arm_joint_3" type="continuous">
    <parent link="arm_half_arm_1_link"/><child link="arm_half_arm_2_link"/>
    <origin xyz="0 -0.21 -0.006" rpy="-1.5708 0 0"/><axis xyz="0 0 1"/>
  </joint>
  <joint name="arm_joint_4" type="revolute">
    <parent link="arm_half_arm_2_link"/><child link="arm_forearm_link"/>
    <origin xyz="0 -0.006 -0.21" rpy="1.5708 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-2.57" upper="2.57" effort="39" velocity="1.4"/>
  </joint>
  <joint name="arm_joint_5" type="continuous">
    <parent link="arm_forearm_link"/><child link="arm_spherical_wrist_1_link"/>
    <origin xyz="0 -0.21 -0.006" rpy="-1.5708 0 0"/><axis xyz="0 0 1"/>
  </joint>
  <joint name="arm_joint_6" type="revolute">
    <parent link="arm_spherical_wrist_1_link"/><child link="arm_spherical_wrist_2_link"/>
    <origin xyz="0 0 -0.106" rpy="1.5708 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-2.09" upper="2.09" effort="9" velocity="1.2"/>
  </joint>
  <joint name="arm_joint_7" type="continuous">
    <parent link="arm_spherical_wrist_2_link"/><child link="arm_bracelet_link"/>
    <origin xyz="0 -0.106 0" rpy="-1.5708 0 0"/><axis xyz="0 0 1"/>
  </joint>
  <joint name="arm_ee_joint" type="fixed">
    <parent link="arm_bracelet_link"/><child link="arm_end_effector_link"/>
    <origin xyz="0 0 -0.06" rpy="3.1416 0 0"/>
  </joint>
  <joint name="arm_tool_joint" type="fixed">
    <parent link="arm_end_effector_link"/><child link="arm_tool_frame"/>
    <origin xyz="0 0 0.12" rpy="0 0 0"/>
  </joint>
  <joint name="arm_grip_base_j" type="fixed">
    <parent link="arm_end_effector_link"/><child link="arm_robotiq_85_base_link"/>
    <origin xyz="0 0 0.014" rpy="0 0 0"/>
  </joint>
  <joint name="arm_grip_lk_j" type="fixed">
    <parent link="arm_robotiq_85_base_link"/><child link="arm_robotiq_85_left_knuckle_link"/>
    <origin xyz="0.03 0 0.05" rpy="0 0 0"/>
  </joint>
  <joint name="arm_grip_rk_j" type="fixed">
    <parent link="arm_robotiq_85_base_link"/><child link="arm_robotiq_85_right_knuckle_link"/>
    <origin xyz="-0.03 0 0.05" rpy="0 0 0"/>
  </joint>
  <joint name="arm_grip_lik_j" type="fixed">
    <parent link="arm_robotiq_85_base_link"/><child link="arm_robotiq_85_left_inner_knuckle_link"/>
    <origin xyz="0.01 0 0.06" rpy="0 0 0"/>
  </joint>
  <joint name="arm_grip_rik_j" type="fixed">
    <parent link="arm_robotiq_85_base_link"/><child link="arm_robotiq_85_right_inner_knuckle_link"/>
    <origin xyz="-0.01 0 0.06" rpy="0 0 0"/>
  </joint>
  <joint name="arm_grip_lf_j" type="fixed">
    <parent link="arm_robotiq_85_left_knuckle_link"/><child link="arm_robotiq_85_left_finger_link"/>
    <origin xyz="0.03 0 0.0" rpy="0 0 0"/>
  </joint>
  <joint name="arm_grip_lft_j" type="fixed">
    <parent link="arm_robotiq_85_left_finger_link"/>
    <child link="arm_robotiq_85_left_finger_tip_link"/>
    <origin xyz="0.01 0 0.05" rpy="0 0 0"/>
  </joint>
  <joint name="arm_grip_rf_j" type="fixed">
    <parent link="arm_robotiq_85_right_knuckle_link"/>
    <child link="arm_robotiq_85_right_finger_link"/>
    <origin xyz="-0.03 0 0.0" rpy="0 0 0"/>
  </joint>
  <joint name="arm_grip_rft_j" type="fixed">
    <parent link="arm_robotiq_85_right_finger_link"/>
    <child link="arm_robotiq_85_right_finger_tip_link"/>
    <origin xyz="-0.01 0 0.05" rpy="0 0 0"/>
  </joint>
</robot>"""


def test_mask_clipped_and_local_backoff_fk_shape():
    m = np.zeros((100, 120), dtype=bool)
    m[20:80, 20:100] = True
    assert bk.mask_clipped(m) == []

    m_bot = m.copy()
    m_bot[96:100, 40:60] = True
    assert bk.mask_clipped(m_bot) == ["bottom"]

    m_tl = np.zeros((100, 120), dtype=bool)
    m_tl[0:5, 0:5] = True
    assert bk.mask_clipped(m_tl) == ["top", "left"]

    urdf = _mini_urdf()
    q0 = np.array([0.20, -0.30, 3.05, -1.70, 0.15, 0.40, 1.30])
    knots = bk._local_backoff_knots(urdf, q0, np.array([-0.08, 0.0, 0.0]))
    assert knots is not None
    assert knots.shape == (11, 7)
    from fridge_peering_mode import kin

    ch = kin.Chain(urdf)
    p0 = ch.fk(q0)[0][:3, 3]
    p1 = ch.fk(knots[-1])[0][:3, 3]
    assert np.allclose(p1 - p0, [-0.08, 0.0, 0.0], atol=2e-3)


def test_solve_fast_local_solves_and_respects_obstacles():
    urdf = _mini_urdf()
    q_now = np.array([0.20, -0.35, 3.05, -1.80, 0.15, 0.40, 1.30])
    chain, T_tip = pre_grasp._cached_tool_chain(urdf)
    T0 = chain.fk(q_now)[0] @ T_tip
    # Target 10 cm ahead along +x from current picture pose
    p_pre = T0[:3, 3] + np.array([0.10, 0.0, 0.0])
    R_pre = T0[:3, :3]
    quat = Rotation.from_matrix(R_pre).as_quat()
    p_grasp = p_pre + 0.08 * R_pre[:, 2]

    class FakePlan:
        def __init__(self, q):
            self.t = np.linspace(0.0, 1.0, 5)
            self.q = np.tile(np.asarray(q, float), (5, 1))
            self.qd = np.zeros_like(self.q)

    class FakeModel:
        def __init__(self, _u):
            pass

        def fk(self, q):
            J = chain.jacobian(q, T_tip)
            T = chain.fk(q)[0] @ T_tip
            return T[:3, 3], Rotation.from_matrix(T[:3, :3]), J[:3], J[3:]

        def follow(self, q, *_a, **_k):
            return FakePlan(q)

    fake_grasp = SimpleNamespace(
        PRE_LIMIT_DEG=[180, 128, 180, 147, 180, 120, 180],
        PRE_J2_MAX_DEG=40.0,
        PRE_MAX_CHANGE_DEG=90.0,
        STREAM_SPEED_SCALE=1.0,
        HYBRID_RAISE_SPEED_MPS=0.05,
        _wrap=lambda d: (np.asarray(d, float) + np.pi) % (2 * np.pi) - np.pi,
    )
    fake_rc = SimpleNamespace(ToolModel=FakeModel, Rejected=RuntimeError)
    fake_stream = SimpleNamespace(
        FilletPath=lambda *a, **k: a,
        ROT_SPEED_RADPS=0.5,
    )

    consts = {
        "PRE_LIMIT_DEG": fake_grasp.PRE_LIMIT_DEG,
        "PRE_J2_MAX_DEG": 40.0,
        "PRE_MAX_CHANGE_DEG": 90.0,
    }
    scene_clear = {"goal_boxes": [], "path_boxes": [], "clear_m": 0.03, "path_clear_m": 0.01}

    t0 = time.monotonic()
    res = pre_grasp.solve_fast_local(
        urdf,
        [(p_pre, quat), (p_pre + 0.02 * R_pre[:, 2], quat)],
        q_now,
        consts,
        p_grasp,
        0.01,
        20.0,
        scene=scene_clear,
        libs=(fake_grasp, fake_rc, fake_stream),
    )
    dt = time.monotonic() - t0
    assert res is not None
    assert dt < 0.5
    assert isinstance(res[0], list) and len(res[0]) >= 1
    assert res[1] == "not needed"


def test_continuous_approach_yolo_latches_unclipped_large_brim(monkeypatch):
    H, W = 100, 100
    c_scan = np.array([0.90, 0.0, 0.28])

    # Frame sequence: (1) far (>0.65m), (2) clipped bottom, (3) tiny (<18%), (4) crisp >=25%
    frames = [
        WristFrame(
            color=np.full((H, W, 3), 10, dtype=np.uint8),
            depth=np.full((H, W), 0.70, dtype=np.float32),
            K=np.array([[100.0, 0, 50.0], [0, 100.0, 50.0], [0, 0, 1.0]]),
            K_depth=None,
            T_S_cam=np.array([[0, 0, 1, 0.10], [-1, 0, 0, 0], [0, -1, 0, 0.28], [0, 0, 0, 1]]),
            stamp_ns=1,
        ),
        WristFrame(
            color=np.full((H, W, 3), 20, dtype=np.uint8),
            depth=np.full((H, W), 0.35, dtype=np.float32),
            K=np.array([[100.0, 0, 50.0], [0, 100.0, 50.0], [0, 0, 1.0]]),
            K_depth=None,
            T_S_cam=np.array([[0, 0, 1, 0.55], [-1, 0, 0, 0], [0, -1, 0, 0.28], [0, 0, 0, 1]]),
            stamp_ns=2,
        ),
        WristFrame(
            color=np.full((H, W, 3), 30, dtype=np.uint8),
            depth=np.full((H, W), 0.35, dtype=np.float32),
            K=np.array([[100.0, 0, 50.0], [0, 100.0, 50.0], [0, 0, 1.0]]),
            K_depth=None,
            T_S_cam=np.array([[0, 0, 1, 0.55], [-1, 0, 0, 0], [0, -1, 0, 0.28], [0, 0, 0, 1]]),
            stamp_ns=3,
        ),
        WristFrame(
            color=np.full((H, W, 3), 40, dtype=np.uint8),
            depth=np.full((H, W), 0.35, dtype=np.float32),
            K=np.array([[100.0, 0, 50.0], [0, 100.0, 50.0], [0, 0, 1.0]]),
            K_depth=None,
            T_S_cam=np.array([[0, 0, 1, 0.55], [-1, 0, 0, 0], [0, -1, 0, 0.28], [0, 0, 0, 1]]),
            stamp_ns=4,
        ),
    ]

    class FakeWrist:
        def __init__(self):
            self.i = 0

        def latest(self):
            f = frames[min(self.i, len(frames) - 1)]
            self.i += 1
            return f

    class _Tensor:
        def __init__(self, arr):
            self._a = np.asarray(arr)

        def cpu(self):
            return self

        def numpy(self):
            return self._a

        def tolist(self):
            return self._a.tolist()

        def __getitem__(self, k):
            return _Tensor(self._a[k])

        def __len__(self):
            return len(self._a)

        def __float__(self):
            return float(self._a)

    class _Boxes:
        def __init__(self, cls, conf, xyxy):
            self.cls = _Tensor(cls)
            self.conf = _Tensor(conf)
            self.xyxy = _Tensor(xyxy)

        def __len__(self):
            return len(self.cls)

    class FakeYOLO:
        def predict(self, bgr, **_k):
            tag = int(bgr[0, 0, 0])
            m = np.zeros((H, W), dtype=np.float32)
            if tag == 20:
                m[60:100, 20:80] = 1.0  # clipped bottom
                xyxy = [[20, 60, 80, 100]]
            elif tag == 30:
                m[40:55, 40:55] = 1.0  # tiny 2.25%
                xyxy = [[40, 40, 55, 55]]
            else:
                m[20:75, 20:75] = 1.0  # unclipped, 30.25% bbox!
                xyxy = [[20, 20, 75, 75]]
            res = SimpleNamespace(
                names={0: "brim"},
                masks=SimpleNamespace(data=_Tensor([m])),
                boxes=_Boxes([0], [0.85], xyxy),
            )
            return [res]

    fake_grasp = SimpleNamespace(
        CONF=0.5,
        GRAB_CLASS="brim",
        AGREE_M=0.025,
        grasp_orientation=lambda _y: np.array([[0, 0, 1], [0, -1, 0], [1, 0, 0]], dtype=float),
        ring_in_frame=lambda m, dm, intr, R, t: (np.array([0.90, 0.0]), 0.084, 0.28, 0.002),
    )

    import sys

    fake_pkg = SimpleNamespace(grasp=fake_grasp)
    monkeypatch.setitem(sys.modules, "grab_container", fake_pkg)
    monkeypatch.setitem(sys.modules, "grab_container.grasp", fake_grasp)

    loader = cs.BrimModelLoader(load_fn=lambda log=None: FakeYOLO())
    det = cs.LocalBrim(loader=loader)
    det.set_wrist(FakeWrist())
    logs = []
    det.start_approach_watch(c_scan, 0.0, log=logs.append)
    deadline = time.monotonic() + 2.0
    while not det.has_approach_brim() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert det.has_approach_brim()
    brim = det.take_approach_brim()
    assert brim is not None
    assert brim.evidence["source"] == "approach_watch"
    assert brim.evidence["bbox_frac"] >= 0.25
    assert any("latched on approach" in s for s in logs)
