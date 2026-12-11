"""tools/float_offset.py: the float demonstration's offset. The can's run-16 numbers from its joint
lists (Alex, snorlax 12-09: 2.3 cm right, 2.1 cm down, 0.1 cm in); a rosbag2 sqlite3 bag read
without ROS; the arm's rest at the end of a recording; the cup's offset in its handle's frame,
fed back through cup_grab.scene_offset to land the grasp where the gripper was floated."""

import json
import sqlite3
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
import test_cup_grab as tcg
from fridge_peering_mode import cup_grab as cg
from fridge_peering_mode import shelf_grab as sg
from test_shelf_grab import CFG, FRONT, near

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import float_offset as fo  # noqa: E402

# snorlax 12-09 run 16: the arm floated to where the can's grasp should be, and #142's planned
# push end (node.py's grab_can_scene_offset_m comment)
FLOATED = [-0.06837506, 0.47611694, -3.09463819, -1.00776146, -0.10237031, 0.25787687, 1.62763564]
PLANNED = [-0.0486, 0.4603, 3.0551, -0.9849, -0.4361, 0.2512, 2.0743]


def csv(q):
    return ",".join(str(v) for v in q)


@pytest.mark.parametrize("model", [False, True])
def test_the_cans_run_16_numbers(tmp_path, model):
    args = ["can", f"--floated={csv(FLOATED)}", f"--planned={csv(PLANNED)}"]
    if model:  # the front's axes from a scan's model (the fridge square to the arm)
        f = {k: np.asarray(v).tolist() for k, v in FRONT.items()}
        (tmp_path / "m.json").write_text(json.dumps({"front": f, "items": []}))
        args.append(f"--model={tmp_path / 'm.json'}")
    out = fo.run(args)
    assert "the floated tool is 0.1 cm in, 2.3 cm right, 2.1 cm down of the planned grasp" in (
        "\n".join(out)
    )
    assert "the approach (tool z) 0.4 deg off the planned" in "\n".join(out)
    assert out[-1] == "grab_can_scene_offset_m: [0.001, -0.023, -0.021]"


def test_the_tool_point_is_the_urdfs_arm_tool_frame():
    chain = fo.tool_chain()
    flange = fo.Chain(fo.URDF.read_text(), tip="arm_end_effector_link")
    T, F = fo.tool_pose(chain, PLANNED), flange.fk(PLANNED)[0]
    assert np.allclose(T[:3, 3], F[:3, 3] + 0.134 * F[:3, 2])  # gen_1_5's tool_z, the sensor puck
    assert np.allclose(T[:3, 3], [1.0768, 0.048, 0.3082], atol=1e-4)


def test_the_current_offset_is_added():
    out = fo.run(["can", f"--floated={csv(FLOATED)}", f"--planned={csv(PLANNED)}",
                  "--current=0.0,-0.023,-0.021"])  # fmt: skip
    assert out[-1] == "grab_can_scene_offset_m: [0.001, -0.046, -0.042]"


# ------------------------------------------------------------------ recordings


def cdr_joint_state(t, names, pos):
    """sensor_msgs/JointState as rosbag2 stores it: CDR, little endian, velocity and effort
    empty."""
    b = bytearray(b"\x00\x01\x00\x00")

    def pad(n):
        while (len(b) - 4) % n:
            b.append(0)

    def u32(v):
        pad(4)
        b.extend(struct.pack("<I", v))

    def string(s):
        u32(len(s) + 1)
        b.extend(s.encode() + b"\x00")

    pad(4)
    b.extend(struct.pack("<iI", int(t), int(round((t % 1) * 1e9))))
    string("")
    u32(len(names))
    for n in names:
        string(n)
    u32(len(pos))
    pad(8)
    b.extend(struct.pack(f"<{len(pos)}d", *pos))
    u32(0)
    u32(0)
    return bytes(b)


def write_bag(path, T, Q, names=None):
    """A rosbag2 sqlite3 bag of /joint_states (and a /tf topic, ignored)."""
    names = names or [f"arm_joint_{i}" for i in range(1, 8)]
    path.mkdir()
    con = sqlite3.connect(path / f"{path.name}_0.db3")
    con.execute("CREATE TABLE topics(id INTEGER PRIMARY KEY, name TEXT, type TEXT, "
                "serialization_format TEXT, offered_qos_profiles TEXT)")  # fmt: skip
    con.execute("CREATE TABLE messages(id INTEGER PRIMARY KEY, topic_id INTEGER, "
                "timestamp INTEGER, data BLOB)")  # fmt: skip
    con.execute("INSERT INTO topics VALUES (1, '/tf', 'tf2_msgs/msg/TFMessage', 'cdr', '')")
    con.execute("INSERT INTO topics VALUES (2, '/joint_states', 'sensor_msgs/msg/JointState', "
                "'cdr', '')")  # fmt: skip
    for k, (t, q) in enumerate(zip(T, Q, strict=True)):
        by = {f"arm_joint_{i}": v for i, v in enumerate(q, start=1)}
        pos = [by.get(n, 0.0) for n in names]
        con.execute("INSERT INTO messages VALUES (?, 2, ?, ?)",
                    (k + 1, int(t * 1e9), cdr_joint_state(t, names, pos)))  # fmt: skip
        con.execute("INSERT INTO messages VALUES (?, 1, ?, ?)", (100000 + k, int(t * 1e9), b"x"))
    con.commit()
    con.close()


def floated_recording():
    """10 s of the arm moving toward FLOATED, then 2 s at rest there with 0.2 mrad of noise."""
    rng = np.random.default_rng(3)
    T = np.arange(0.0, 12.0, 0.02) + 1.79e9
    s = np.clip((T - T[0]) / 10.0, 0.0, 1.0)[:, None]
    start = np.asarray(FLOATED) + 0.3
    Q = start + s * (np.asarray(FLOATED) - start)
    Q[T - T[0] >= 10.0] += rng.normal(0.0, 0.0002, Q[T - T[0] >= 10.0].shape)
    return T, Q


def test_a_bag_is_read_without_ros_and_its_end_rest_is_the_floated_pose(tmp_path):
    T, Q = floated_recording()
    names = ["arm_robotiq_85_left_knuckle_joint", *[f"arm_joint_{i}" for i in range(1, 8)]]
    write_bag(tmp_path / "jog", T, Q, names)
    Tb, Qb = fo.read_bag(tmp_path / "jog")
    assert np.allclose(Tb, T, atol=1e-6) and np.allclose(Qb, Q)
    q, how = fo.rest(Tb, Qb)
    assert np.max(np.abs(q - FLOATED)) < 4e-4 and "WARNING" not in how
    assert "2.0" in how or "1.9" in how  # about the last 2 s
    out = fo.run(["can", f"--floated={tmp_path / 'jog'}", f"--planned={csv(PLANNED)}"])
    assert out[-1] == "grab_can_scene_offset_m: [0.001, -0.023, -0.021]"


def test_the_demonstration_not_home_however_long_the_arm_rests_at_home(tmp_path):
    """jog4 (snorlax 12-09): 120 s at home before, the demonstration's final pose 90 s, home again
    at the end. The longest rest away from home is the demonstration's; --window picks another,
    warned when it is home."""
    T = np.arange(0.0, 60.0, 0.05)
    home, demo = np.asarray(fo.HOME_Q), np.asarray(FLOATED)
    Q = np.where(((T < 25.0) | (T >= 45.0))[:, None], home, demo)  # home 25 s, the demo 20 s, home
    ramp = (T >= 25.0) & (T < 27.0)
    Q[ramp] = home + ((T[ramp] - 25.0) / 2.0)[:, None] * (demo - home)
    np.savez(tmp_path / "jog.npz", js=np.c_[T + 1.79e9, Q], odom=np.zeros((3, 4)))
    out = fo.run(["can", f"--floated={tmp_path / 'jog.npz'}", f"--planned={csv(PLANNED)}"])
    text = "\n".join(out)
    assert "the longest still stretch, 27.0-45.0 s" in text and "WARNING" not in text
    assert out[-1] == "grab_can_scene_offset_m: [0.001, -0.023, -0.021]"
    assert sum(line.startswith("  still ") for line in out) == 3  # the stretches over 5 s listed
    out = fo.run(["can", f"--floated={tmp_path / 'jog.npz'}", f"--planned={csv(PLANNED)}",
                  "--window=50,59"])  # fmt: skip
    assert any("WARNING: this pose's tool is 0 cm from home's" in line for line in out)


def test_an_npz_and_a_sample_at_a_time(tmp_path):
    T, Q = floated_recording()
    np.savez(tmp_path / "jog.npz", T=T, Q=Q)
    Tn, Qn = fo.read_joints(tmp_path / "jog.npz")
    q, how = fo.rest(Tn, Qn, at=5.0)
    assert np.allclose(q, Q[250]) and "5.00 s" in how
    q, how = fo.rest(Tn, Qn, window=(10.5, 11.5))
    assert np.max(np.abs(q - FLOATED)) < 2e-4 and "WARNING" not in how
    _, how = fo.rest(Tn, Qn, window=(2.0, 4.0))
    assert "WARNING: the arm moved" in how


def test_a_recording_that_ends_moving_is_warned():
    T, Q = floated_recording()
    _, how = fo.rest(T[:400], Q[:400])
    assert "WARNING: still for less than 0.5 s" in how


def test_joints_wrap_at_pi_when_averaged():
    T = np.arange(5.0)
    Q = np.zeros((5, 7))
    Q[:, 2] = [np.pi - 0.0005, -np.pi + 0.0005, np.pi - 0.0005, -np.pi + 0.0005, np.pi - 0.0005]
    q, _ = fo.rest(T, Q)
    assert abs(abs(q[2]) - np.pi) < 1e-3  # not 0: the mean on the circle


# ------------------------------------------------------------------ the cup, in its handle's frame


def handle_and_floated(off):
    """The handle where the scan's cup puts it, and the arm's joints with the tool at its
    inside_top grasp point plus `off` (up, left, out of the window) in its frame."""
    front = near(0.2)
    c = tcg.cup(front=front)
    p, R = cg.nominal_handle(c, front)
    want = p + R @ np.asarray(cg.SITE["drinking.grasp.inside_top_m"]) + R @ np.asarray(off)
    chain = fo.tool_chain()
    T_goal = np.eye(4)
    T_goal[:3, :3] = np.column_stack([R[:, 0], -R[:, 1], -R[:, 2]])  # z into the window
    T_goal[:3, 3] = want
    seed = np.radians([0.0, 40.0, 180.0, -100.0, 0.0, -50.0, 90.0])
    q, why = chain.ik(T_goal, seed)
    assert q is not None, why
    return c, front, p, R, q


def test_the_cups_offset_is_in_its_handles_frame_and_lands_the_grasp_on_the_float(tmp_path):
    off = [0.012, -0.03, 0.006]  # 1.2 cm up, 3 cm right, 6 mm out of the window
    c, front, p, R, q = handle_and_floated(off)
    (tmp_path / "h.json").write_text(json.dumps({"handle": {"p": p.tolist(), "R": R.tolist()}}))
    out = fo.run(["cup", f"--floated={csv(q)}", f"--handle={tmp_path / 'h.json'}", "--grasp=both"])
    text = "\n".join(out)
    assert "[inside_top] the floated tool is 1.2 cm up, 3.0 cm right, 0.6 cm out" in text
    assert "[inside_top] grab_cup_scene_offset_m: [0.012, -0.03, 0.006]" in text
    assert "[pre] grab_cup_scene_offset_m: [0.012, -0.03, -0.127]" in text  # 13.3 cm short of pre
    # the parameter fed back: the grab's inside_top moves onto the floated tool point
    cfg = {**sg.PARAMS, **CFG, "grab_cup_scene_offset_m": off}
    h = tcg.FakeHandle(p, R)
    h2, *_ = cg.moved_scene(h, c, front, cg.scene_offset(h, cfg))
    inside = h2.p + R @ np.asarray(cg.SITE["drinking.grasp.inside_top_m"])
    assert np.allclose(inside, fo.tool_pose(fo.tool_chain(), q)[:3, 3], atol=1e-4)


def test_the_cups_handle_from_the_scans_model(tmp_path):
    off = [0.0, 0.02, 0.0]
    c, front, p, R, q = handle_and_floated(off)
    model = {"front": {k: np.asarray(v).tolist() for k, v in front.items()},
             "cfg": {}, "items": [c.to_dict()]}  # fmt: skip
    (tmp_path / "m.json").write_text(json.dumps(model))
    hp, hR = fo.model_handle(tmp_path / "m.json", c.item_id)
    assert np.allclose(hp, p, atol=2e-4) and np.allclose(hR, R)  # (to_dict rounds to 0.1 mm)
    out = fo.run(["cup", f"--floated={csv(q)}", f"--model={tmp_path / 'm.json'}",
                  f"--item={c.item_id}", "--grasp=inside_top"])  # fmt: skip
    assert out[-1] == "[inside_top] grab_cup_scene_offset_m: [0.0, 0.02, 0.0]"
    with pytest.raises(ValueError, match="no cup_9"):
        fo.model_handle(tmp_path / "m.json", "cup_9")
