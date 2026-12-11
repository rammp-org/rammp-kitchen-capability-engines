"""The grab pipeline's move out (docs/grab-pipeline-spec.md, step 1): the arm from the fridge look
to the item's pre-look pose on a route computed and body-checked before Grab is pressed, so the arm
moves the moment it is.

    plan(...)     one route (pure, nothing moves): the guided route Alex hand-guided on 12-09 in
                  float (DIRECT_PATH_Q, the look-at to the can, arm joints), its tool positions
                  followed to PRE_LOOK_LEAD_M short of the pre-look pose along the arm's x: the
                  guided joints for the first DIRECT_LEVEL_FROM of the way, then the chain's local
                  IK every FREE_KNOT_M with the gripper rolled level over DIRECT_ROLL_SPAN (Alex's
                  "twisted wrist" is its roll; levelling its pitch took the elbow onto the lap,
                  run 8); then a straight leg to the pre-look pose itself (the can's: #142's own
                  pre-grasp, so its pre-grasp IK search is skipped). Paced knot by knot (the tool
                  at most DIRECT_SPEED_MPS, no joint past JOINT_SPEED_RAD_S), min-jerk over all.
                  A pre-look pose past the guided route's reach by more than DIRECT_DRIVE_MIN_M:
                  no route; the chair drives in first (the pipeline's drive prompt).
    RouteCache    every item's route, from where the arm will be when Grab is pressed on it (the
                  item's pan twitch goal, else the look-at's end), computed in a thread after the
                  scan and checked by the move guard as it will be sent (move_guard remembers it:
                  the same path is not checked again at the press).

This is ApproachViews._direct of 12-09 (robot runs 17 and 24 brought the can home) split in two:
the same route, but planned and checked while the user is still choosing.
"""

from __future__ import annotations

import math
import os
import threading
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from . import body_layers, demo_corridors, forked
from . import geometry as geo

# Alex's hand-guided path 12-09 (bag jog2, float): the look-at to the can on its shelf, the
# fingers round it; joints (rad) every <= 0.03 rad. The move out follows it (plan)
DIRECT_PATH_Q = (
    (0.4824, -1.9891, -2.9968, -2.1127, -0.3492, -1.3539, 1.6739),
    (0.5007, -1.9574, -3.0117, -2.1127, -0.3541, -1.3319, 1.6739),
    (0.5077, -1.9271, -3.0145, -2.1127, -0.3558, -1.3176, 1.6739),
    (0.5106, -1.8947, -3.0147, -2.1127, -0.3567, -1.3021, 1.6739),
    (0.5106, -1.8600, -3.0146, -2.1127, -0.3579, -1.2860, 1.6739),
    (0.5105, -1.8280, -3.0135, -2.1127, -0.3586, -1.2710, 1.6739),
    (0.5104, -1.7954, -3.0121, -2.1127, -0.3596, -1.2559, 1.6739),
    (0.5100, -1.7617, -3.0111, -2.1127, -0.3606, -1.2406, 1.6739),
    (0.5088, -1.7269, -3.0103, -2.1125, -0.3623, -1.2245, 1.6739),
    (0.5070, -1.6952, -3.0103, -2.1104, -0.3642, -1.2100, 1.6739),
    (0.5064, -1.6628, -3.0103, -2.1060, -0.3674, -1.1956, 1.6740),
    (0.5059, -1.6298, -3.0103, -2.1007, -0.3713, -1.1809, 1.6740),
    (0.5056, -1.5966, -3.0103, -2.0954, -0.3757, -1.1663, 1.6740),
    (0.5056, -1.5624, -3.0105, -2.0901, -0.3804, -1.1517, 1.6743),
    (0.5056, -1.5296, -3.0115, -2.0855, -0.3849, -1.1377, 1.6745),
    (0.5056, -1.4967, -3.0132, -2.0818, -0.3892, -1.1240, 1.6753),
    (0.5056, -1.4644, -3.0158, -2.0790, -0.3933, -1.1106, 1.6767),
    (0.5056, -1.4324, -3.0191, -2.0761, -0.3973, -1.0980, 1.6786),
    (0.5056, -1.4002, -3.0230, -2.0722, -0.4015, -1.0851, 1.6812),
    (0.5057, -1.3677, -3.0284, -2.0667, -0.4065, -1.0724, 1.6839),
    (0.5057, -1.3356, -3.0350, -2.0602, -0.4123, -1.0595, 1.6867),
    (0.5057, -1.3026, -3.0424, -2.0528, -0.4188, -1.0465, 1.6894),
    (0.5057, -1.2696, -3.0499, -2.0451, -0.4256, -1.0339, 1.6919),
    (0.5057, -1.2369, -3.0570, -2.0368, -0.4323, -1.0214, 1.6943),
    (0.5056, -1.2050, -3.0638, -2.0284, -0.4390, -1.0099, 1.6965),
    (0.5056, -1.1734, -3.0706, -2.0197, -0.4455, -0.9989, 1.6985),
    (0.5048, -1.1420, -3.0769, -2.0105, -0.4518, -0.9878, 1.7004),
    (0.5036, -1.1104, -3.0820, -2.0004, -0.4578, -0.9768, 1.7018),
    (0.5023, -1.0791, -3.0859, -1.9898, -0.4634, -0.9661, 1.7030),
    (0.5008, -1.0482, -3.0900, -1.9792, -0.4686, -0.9557, 1.7040),
    (0.4992, -1.0168, -3.0949, -1.9683, -0.4738, -0.9453, 1.7051),
    (0.4986, -0.9839, -3.1009, -1.9573, -0.4790, -0.9346, 1.7057),
    (0.4985, -0.9502, -3.1078, -1.9457, -0.4841, -0.9239, 1.7059),
    (0.4980, -0.9187, -3.1138, -1.9345, -0.4888, -0.9141, 1.7060),
    (0.4977, -0.8843, -3.1203, -1.9212, -0.4930, -0.9028, 1.7064),
    (0.4977, -0.8508, -3.1278, -1.9073, -0.4971, -0.8915, 1.7065),
    (0.4977, -0.8204, -3.1349, -1.8958, -0.5005, -0.8817, 1.7065),
    (0.4977, -0.7900, -3.1426, -1.8853, -0.5038, -0.8733, 1.7065),
    (0.4976, -0.7555, -3.1514, -1.8740, -0.5070, -0.8656, 1.7065),
    (0.4967, -0.7230, -3.1611, -1.8626, -0.5099, -0.8596, 1.7064),
    (0.4967, -0.6904, -3.1673, -1.8431, -0.5116, -0.8514, 1.7058),
    (0.4967, -0.6569, -3.1679, -1.8253, -0.5119, -0.8428, 1.7050),
    (0.4967, -0.6256, -3.1722, -1.8138, -0.5119, -0.8366, 1.7041),
    (0.4967, -0.5947, -3.1745, -1.8018, -0.5120, -0.8270, 1.7025),
    (0.4967, -0.5637, -3.1770, -1.7808, -0.5159, -0.7975, 1.6979),
    (0.4951, -0.5398, -3.1889, -1.7670, -0.5224, -0.7671, 1.6948),
    (0.4906, -0.5143, -3.2061, -1.7595, -0.5298, -0.7351, 1.6931),
    (0.4857, -0.4890, -3.2255, -1.7568, -0.5370, -0.7020, 1.6922),
    (0.4804, -0.4658, -3.2448, -1.7558, -0.5431, -0.6691, 1.6922),
    (0.4740, -0.4420, -3.2653, -1.7551, -0.5490, -0.6344, 1.6922),
    (0.4688, -0.4209, -3.2827, -1.7541, -0.5534, -0.6027, 1.6922),
    (0.4639, -0.4002, -3.3002, -1.7506, -0.5570, -0.5694, 1.6924),
    (0.4589, -0.3819, -3.3174, -1.7442, -0.5599, -0.5349, 1.6929),
    (0.4544, -0.3629, -3.3357, -1.7362, -0.5619, -0.5006, 1.6938),
    (0.4518, -0.3457, -3.3504, -1.7281, -0.5628, -0.4702, 1.6946),
    (0.4503, -0.3246, -3.3655, -1.7188, -0.5628, -0.4359, 1.6954),
    (0.4502, -0.2996, -3.3778, -1.7109, -0.5616, -0.4018, 1.6964),
    (0.4500, -0.2757, -3.3899, -1.7013, -0.5593, -0.3686, 1.6971),
    (0.4492, -0.2519, -3.4030, -1.6888, -0.5560, -0.3352, 1.6977),
    (0.4473, -0.2289, -3.4163, -1.6748, -0.5521, -0.3032, 1.6983),
    (0.4443, -0.2043, -3.4301, -1.6608, -0.5467, -0.2717, 1.6985),
    (0.4409, -0.1770, -3.4435, -1.6472, -0.5407, -0.2405, 1.6987),
    (0.4364, -0.1486, -3.4579, -1.6330, -0.5336, -0.2100, 1.6989),
    (0.4302, -0.1185, -3.4727, -1.6154, -0.5260, -0.1792, 1.6989),
    (0.4246, -0.0872, -3.4857, -1.5961, -0.5177, -0.1490, 1.6990),
    (0.4197, -0.0568, -3.4967, -1.5752, -0.5090, -0.1196, 1.6990),
    (0.4141, -0.0227, -3.5072, -1.5494, -0.4988, -0.0864, 1.6990),
    (0.4080, 0.0106, -3.5158, -1.5254, -0.4884, -0.0555, 1.6990),
    (0.4009, 0.0423, -3.5229, -1.5041, -0.4779, -0.0270, 1.6990),
    (0.3917, 0.0758, -3.5291, -1.4821, -0.4661, 0.0014, 1.6990),
    (0.3815, 0.1068, -3.5352, -1.4599, -0.4544, 0.0268, 1.6989),
    (0.3693, 0.1381, -3.5391, -1.4327, -0.4418, 0.0536, 1.6989),
    (0.3578, 0.1697, -3.5398, -1.4022, -0.4288, 0.0844, 1.6989),
    (0.3488, 0.2000, -3.5397, -1.3805, -0.4190, 0.1106, 1.6989),
    (0.3356, 0.2315, -3.5386, -1.3556, -0.4113, 0.1378, 1.6989),
    (0.3238, 0.2625, -3.5347, -1.3287, -0.4060, 0.1650, 1.6989),
    (0.3143, 0.2898, -3.5304, -1.2975, -0.4041, 0.1894, 1.6989),
    (0.3042, 0.3174, -3.5292, -1.2669, -0.4040, 0.2082, 1.6989),
    (0.2942, 0.3475, -3.5275, -1.2367, -0.4023, 0.2188, 1.6988),
    (0.2798, 0.3611, -3.5205, -1.2285, -0.3997, 0.2497, 1.6987),
    (0.2619, 0.3913, -3.5212, -1.2154, -0.4007, 0.2752, 1.6987),
    (0.2580, 0.4214, -3.5217, -1.2194, -0.4013, 0.2850, 1.6975),
    (0.2593, 0.4212, -3.5204, -1.2378, -0.3938, 0.2857, 1.6974),
)

# the route stops this far short of the pre-look pose along the arm's x, then a straight leg to it
# (12-09: the guided route stopped 12 cm short of the can's grasp point, #142's pre-grasp is 8 cm
# along its 10-deg nose-down approach short of it: 12 - 7.9 cm)
PRE_LOOK_LEAD_M = 0.04
# the wrist levelled between these fractions of the guided route (offline from run 7's look-at:
# from the start J4 met its limit at 22%; 0.5-0.8 solves with at most 1.7 deg a 5 mm knot, J6 42)
DIRECT_LEVEL_FROM, DIRECT_ROLL_SPAN = 0.3, 0.3  # the guided joints to 30%; level over 30% more
DIRECT_KNOT_JUMP_DEG = 10.0  # a 5 mm knot turning a joint more than this: a flip, not this route
KNOT_M = 0.005  # a knot (the chain's local IK) at least every 5 mm (the leg onto the pre-look)
# ... and on the levelled guided route, in free space (12-09 reviewer: 40% fewer IK calls; offline
# on run 27's five items the largest joint step a knot 2.0-4.6 deg at 5 mm, 2.0-4.5 at 1 cm, the
# same routes within 0.1 s; DIRECT_KNOT_JUMP_DEG is 10)
FREE_KNOT_M = 0.01
DIRECT_SPEED_MPS = 0.16  # consistent tool cruise along the route (smooth min-jerk)
JOINT_SPEED_RAD_S = 0.65  # consistent joint pace across pickup moves (Kinova limit 1.39 rad/s)
# Keep the final NEAR_ITEM_M smoother/steadier so continuous YOLO gets crisp frames while moving in
NEAR_ITEM_M, NEAR_ITEM_MPS = 0.16, 0.12
CLEAR_FROM_M, CLEAR_RAMP_M = 0.15, 0.10
# Alex 12-09 ("we already have the implementation to drive closer during the grab"): a pre-look
# pose past the guided route's reach by more than this: the chair drives in (the session's
# drive-in: the arm held, the fences, auto_grab) by the excess (plus the extra), then the route
# Alex 12-09 run 1 (lap 4.5 cm at the edge of reach): the extra 0.01 -> 0.21, the chair 20 cm
# closer than the least drive so the move out ends short of full extension; still capped by
# chair_room (approach_base_max_m) and the held arm's ride check, refused only short of the need
# Alex 12-09 (float demos 01/03/04): all three strategies now stop at the close-up picture pose
# (~24-27 cm before the grasp). In Alex's demos, picture pose tool.x = 0.79-0.84 m puts the final
# grasp right in the arm's 1.03-1.07 m sweet spot (J1 > 0, person >= 10.3 cm). Trigger chair
# drive-in when pre_look.x > 0.80 m, with 4 cm extra margin.
COMFORT_REACH_X_M = 0.80
DIRECT_DRIVE_MIN_M, DIRECT_DRIVE_EXTRA_M = 0.02, 0.04
AT_POSE_M, AT_POSE_DEG = 0.01, 3.0  # the arm this near the pre-look pose: it is there
START_TOL_RAD = 0.03  # a cached route is sent only from within this of its start (move_guard's)
# ... and from further, up to this (every joint), blended in from where the arm is (blended): the
# pan twitch's turn toward the selection (twitch.MAX_JOINT_RAD, the most a twitch turns a joint)
BLEND_MAX_RAD = math.radians(15.0)
BLEND_MIN_S = 0.5  # the blend fades the offset out over this at least ...
BLEND_JOINT_RAD_S = 0.6  # ... and long enough that the fade's own peak joint speed stays under this


@dataclass(frozen=True)
class Variant:
    """One way of following the guided route (plan): its own joints up to `level_from` of the way,
    the gripper rolled level over `roll_span` more, the route ending `lead_m` short of the pre-look
    pose along the arm's x (then a straight leg). `aim`: after `level_from` (once past the user's
    forearm), smoothly blend lateral y and upward z onto the target pre-look pose instead of
    swinging right along DIRECT_PATH_Q and veering left at the end. `procedural`: 2-stage smooth
    cubic Bezier (q0 -> forearm-clear waypoint -> fridge-front staging point -> T_pre) solved with
    an elbow-out null-space pole vector (no hand-recorded middle knots, straight +x entry)."""

    name: str
    level_from: float
    roll_span: float
    lead_m: float
    aim: bool = False
    procedural: bool = False
    demo: bool = False
    elbow_out: bool = False


# Procedural staging route's two reference postures (from Alex's 12-09 float demo: J1 > 0, J3 ~ +3)
PROC_CLEAR_Q = np.asarray(demo_corridors.DEMO_TOP_CAN_SEG1_Q[12], dtype=float)
PROC_COMFORT_Q = np.asarray(demo_corridors.DEMO_TOP_CAN_SEG1_Q[-1], dtype=float)
PROC_REST_GAIN = 0.22  # null-space elbow-out pole vector gain in kin.Chain.ik
PROC_ELBOW_OUT_J1 = 0.85  # rad (+49 deg): keeps upper arm > 10 cm off lap for close/right items
PROC_ELBOW_OUT_GAIN = 0.55

# the route and its alternatives (recovery: a route the body check refuses, or with no local IK,
# is replaced by the next before Grab is pressed; each is planned and checked like the first):
# procedural (2-stage C2 Bezier + elbow pole vector), procedural elbow-out (for close/right items),
# demo (Alex's 12-09 height-matched corridor), then aimed and the original guided fallbacks
VARIANTS = (
    Variant("procedural", DIRECT_LEVEL_FROM, DIRECT_ROLL_SPAN, PRE_LOOK_LEAD_M, procedural=True),
    Variant(
        "procedural elbow-out",
        DIRECT_LEVEL_FROM,
        DIRECT_ROLL_SPAN,
        PRE_LOOK_LEAD_M,
        procedural=True,
        elbow_out=True,
    ),
    Variant("demo", DIRECT_LEVEL_FROM, DIRECT_ROLL_SPAN, PRE_LOOK_LEAD_M, demo=True),
    Variant("aimed", DIRECT_LEVEL_FROM, DIRECT_ROLL_SPAN, PRE_LOOK_LEAD_M, aim=True),
    Variant("guided", DIRECT_LEVEL_FROM, DIRECT_ROLL_SPAN, PRE_LOOK_LEAD_M),
    Variant("guided joints to 50%", 0.5, DIRECT_ROLL_SPAN, PRE_LOOK_LEAD_M),
    Variant("slow roll", DIRECT_LEVEL_FROM, 0.6, PRE_LOOK_LEAD_M),
    Variant("long leg", DIRECT_LEVEL_FROM, DIRECT_ROLL_SPAN, 0.08),
)


def blended(path, q_now):
    """`path` (a JointPath, at rest at its start) sent from joints q_now instead of its first point
    (reviewer 12-09: 0.4 s of twitch back to the route's start at every press): the offset faded
    out min-jerk over the route's first BLEND_MIN_S s, or longer so the fade alone turns no joint
    faster than BLEND_JOINT_RAD_S (0.3: half the twitch's own JOINT_SPEED_RAD_S, which turned
    the same offset in 0.3 s). The route's own timing is kept; every point after the fade is the
    route's, bit for bit (the move guard's check of the route, remembered, covers them: it checks
    the new points only). None when q_now is further than BLEND_MAX_RAD from the start, or the
    fade would not end before the route does."""
    from .base_follow import JointPath

    q, t = np.asarray(path.q, dtype=float), np.asarray(path.t, dtype=float)
    d = _wrapped(np.asarray(q_now, dtype=float) - q[0])
    big = float(np.max(np.abs(d)))
    if big > BLEND_MAX_RAD:
        return None
    T = max(BLEND_MIN_S, 1.875 * big / BLEND_JOINT_RAD_S)
    k = int(np.searchsorted(t, T))
    if k >= len(t) - 1:
        return None
    x = t[:k] / T
    fade = 1.0 - (10 * x**3 - 15 * x**4 + 6 * x**5)
    q2 = q.copy()
    q2[:k] = q[:k] + np.outer(fade, d)  # q2[0]: q_now on the route's turn of its free joints
    qd2 = np.array(path.qd, dtype=float, copy=True)
    qd2[: k + 1] = np.gradient(q2[: k + 2], t[: k + 2], axis=0)[: k + 1]
    qd2[0] = 0.0
    return JointPath(True, "", t.copy(), q2, qd2)


def _wrapped(dq):
    """A joint step with the continuous joints' wrapped to (-pi, pi]."""
    dq = np.array(dq, dtype=float)
    c = list(body_layers.CONTINUOUS)
    dq[c] = (dq[c] + math.pi) % (2 * math.pi) - math.pi
    return dq


def rolled(R):
    """R turned about its z (the tool's approach) until its x is level (Alex's first jog)."""
    z, x = R[:, 2], R[:, 0]
    h = np.cross(np.array([0.0, 0.0, 1.0]), z)
    nh = float(np.linalg.norm(h))
    if nh < 1e-6:
        return R
    h /= nh
    h = h if float(x @ h) >= 0.0 else -h
    ang = math.atan2(float(np.cross(x, h) @ z), float(x @ h))
    return Rotation.from_rotvec(z * ang).as_matrix() @ R


@dataclass
class Pace:
    """The route's tool and joint speeds (plan): v_slow (DIRECT_SPEED_MPS) and w_slow
    (JOINT_SPEED_RAD_S) near the user, rising to v_fast (approach_route_fast_mps) and w_fast
    (approach_route_fast_joint_rad_s) where `clearance(q)` (the least distance from the arm at q to
    the person's boxes and the forearm, m) is CLEAR_FROM_M + CLEAR_RAMP_M or more; linear between.
    Alex 12-09: the ceiling the microwave capability runs at (0.16 m/s, 0.85 rad/s)."""

    v_slow: float = DIRECT_SPEED_MPS
    v_fast: float = DIRECT_SPEED_MPS
    clearance: object = None
    w_slow: float = JOINT_SPEED_RAD_S
    w_fast: float = JOINT_SPEED_RAD_S
    batch_clearance: object = None

    @classmethod
    def of(cls, cfg, guard):
        """From the node's config and the move guard (batched SphereBodyChecker when available)."""

        def clearance(q):
            got = guard.measure([q])
            person = float(got.person_m)
            if hasattr(got, "forearm_m") and person >= 0.10:
                return float(got.forearm_m)
            return min(person, float(getattr(got, "forearm_m", math.inf)))

        def batch_clearance(q_k):
            fn = getattr(guard, "knot_clearances", None)
            if fn is None:
                return None
            got = fn(q_k)
            if got is None:
                return None
            person, forearm = got
            return np.where(person >= 0.10, forearm, np.minimum(person, forearm))

        v_fast = float(cfg.get("approach_route_fast_mps", DIRECT_SPEED_MPS))
        w_fast = float(cfg.get("approach_route_fast_joint_rad_s", JOINT_SPEED_RAD_S))
        return cls(
            DIRECT_SPEED_MPS,
            max(DIRECT_SPEED_MPS, v_fast),
            clearance,
            JOINT_SPEED_RAD_S,
            max(JOINT_SPEED_RAD_S, w_fast),
            batch_clearance,
        )

    def speeds(self, q_k, a_k) -> np.ndarray:
        """Each stretch's tool speed (m/s) between knots q_k at path lengths a_k."""
        return self.limits(q_k, a_k)[0]

    def limits(self, q_k, a_k, checkpoint=lambda: None) -> tuple:
        """(tool speed m/s, joint speed rad/s) of each stretch between knots q_k at path lengths
        a_k: the clearance ramp; the last NEAR_ITEM_M at most NEAR_ITEM_MPS and w_slow."""
        n = len(a_k) - 1
        v, w = np.full(n, float(self.v_slow)), np.full(n, float(self.w_slow))
        fast = self.v_fast > self.v_slow or self.w_fast > self.w_slow
        if fast and (self.batch_clearance is not None or self.clearance is not None):
            d = None
            if self.batch_clearance is not None:
                checkpoint()
                d = self.batch_clearance(q_k)
            if d is None and self.clearance is not None:
                ds = []
                for q in q_k:
                    checkpoint()
                    ds.append(self.clearance(q))
                d = np.array(ds)
            if d is not None:
                f = np.clip((np.minimum(d[:-1], d[1:]) - CLEAR_FROM_M) / CLEAR_RAMP_M, 0.0, 1.0)
                v = self.v_slow + (self.v_fast - self.v_slow) * f
                w = self.w_slow + (self.w_fast - self.w_slow) * f
        near = np.asarray(a_k[1:]) > float(a_k[-1]) - NEAR_ITEM_M
        v[near] = np.minimum(v[near], NEAR_ITEM_MPS)
        w[near] = np.minimum(w[near], self.w_slow)
        return v, w


@dataclass
class Route:
    """A move out (plan). `path` None when there is none (`why`); `excess_m` > 0: the pre-look
    pose is that far (along the chair's forward axis) past the guided route's reach."""

    q0: np.ndarray
    path: object = None  # base_follow.JointPath, timed, at rest at both ends
    why: str = ""
    excess_m: float = 0.0
    at_pre_look: bool = False  # it ends on the pre-look pose (else at the guided route's end)
    leg_why: str = ""  # why it does not (no leg to it)
    T_end: np.ndarray | None = None  # the tool pose it ends on (the chain's base frame)
    knots: list = field(default_factory=list)  # [(s, joints)]
    length_m: float = 0.0
    checked: object = None  # the guard's check of path.q (body_layers.PathCheck)
    seconds: float = 0.0  # to plan and check
    variant: str = VARIANTS[0].name  # the Variant it follows
    tried: list = field(default_factory=list)  # [(variant, why)] of the ones refused before it


def _plan_demo_ik(lv, T_cam_G, T_G_cam, q0, T_pre, out, checkpoint):
    """Height-matched demonstrated corridor (Alex 2026-12-09 float demos):
    1) Smoothly blend q0 onto the demonstrated home -> picture corridor (keeping J1 > 0 and J3 ~ +3
       so the shoulder stays >= 10.3 cm off person/lap and >= 1.2 cm off the armrest).
    2) Follow Alex's exact joint trajectory up to ~8 cm before T_pre along +x.
    3) Finish with a short, straight Cartesian leg onto T_pre, with the null-space pole vector
       pulled toward the demonstrated posture at matching x so J1 never flips toward the lap.
    """
    logs: list[str] = []
    p_t, R_t = T_pre[:3, 3], T_pre[:3, :3]
    if float(p_t[2]) < 0.34:
        cname, raw_q = "mid_container", demo_corridors.DEMO_MID_CONTAINER_FULL_Q
    elif float(p_t[2]) > 0.41:
        cname, raw_q = "top_cup", demo_corridors.DEMO_TOP_CUP_FULL_Q
    else:
        cname, raw_q = "top_can", demo_corridors.DEMO_TOP_CAN_FULL_Q

    demo_q = body_layers.unwrap(np.asarray(raw_q, dtype=float))
    # Unwrap entire corridor relative to q0 so continuous joints take the short way
    shift0 = _wrapped(demo_q[0] - q0) - (demo_q[0] - q0)
    demo_q = demo_q + shift0
    # Smooth cubic fade-out of the start offset (look-at vs home) over the first 8 knots
    d0 = q0 - demo_q[0]
    k_blend = min(8, len(demo_q) - 1)
    q_corr = demo_q.copy()
    for i in range(k_blend + 1):
        u = i / max(k_blend, 1)
        fade = 1.0 - (3.0 * u * u - 2.0 * u * u * u)
        q_corr[i] = demo_q[i] + fade * d0

    tools = lv.cameras(q_corr) @ T_cam_G
    tx = tools[:, 0, 3]
    # Stop on the corridor ~8 cm short of T_pre along +x (at least knot 10 so we clear the forearm)
    stop_x = float(p_t[0]) - 0.08
    below = np.where(tx <= stop_x)[0]
    m = int(below[-1]) if len(below) else min(12, len(q_corr) - 1)
    m = max(min(10, len(q_corr) - 1), min(m, len(q_corr) - 1))

    pts1 = tools[: m + 1, :3, 3]
    s1 = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts1, axis=0), axis=1))]
    knots = [(float(s1[i]), q_corr[i].copy()) for i in range(m + 1)]

    T_m = tools[m]
    p_m, R_m = T_m[:3, 3], T_m[:3, :3]
    dist = float(np.linalg.norm(p_t - p_m))
    ang = math.degrees(Rotation.from_matrix(R_m.T @ R_t).magnitude())
    n_leg = max(6, int(math.ceil(dist / FREE_KNOT_M)), int(math.ceil(ang / 3.0)))
    slerp = Slerp([0.0, 1.0], Rotation.from_matrix([R_m, R_t]))
    has_chain = (
        hasattr(lv, "chain")
        and hasattr(lv, "T_ee_cam")
        and "goal" not in getattr(lv, "__dict__", {})
    )

    q, prev_p, arc = q_corr[m].copy(), p_m, float(s1[-1])
    for k in range(1, n_leg + 1):
        checkpoint()
        u = k / n_leg
        w = 3.0 * u * u - 2.0 * u * u * u
        p_k = (1.0 - u) * p_m + u * p_t
        R_k = slerp(w).as_matrix()
        T_k = geo.make_transform(R_k, p_k) @ T_G_cam
        if has_chain:
            # Pull null-space toward Alex's demonstrated joint pose at matching x
            j_ref = int(np.argmin(np.abs(tx - float(p_k[0]))))
            q_rest = q + _wrapped(q_corr[j_ref] - q)
            got_q, gwhy = lv.chain.ik(T_k, q, lv.T_ee_cam, q_rest=q_rest, rest_gain=0.18)
        else:
            got_q, gwhy = lv.goal(T_k, q)
        if got_q is None:
            out.why = f"the demo route ({cname}): no local IK {u:.0%} on the leg ({gwhy})"
            break
        got_q = q + _wrapped(np.asarray(got_q, dtype=float) - q)
        jump = np.abs(got_q - q)
        if math.degrees(float(jump.max())) > DIRECT_KNOT_JUMP_DEG:
            out.why = (
                f"the demo route ({cname}): J{int(jump.argmax()) + 1} jumps "
                f"{math.degrees(float(jump.max())):.0f} deg {u:.0%} on the leg"
            )
            break
        arc += float(np.linalg.norm(p_k - prev_p))
        knots.append((arc, got_q))
        q, prev_p = got_q, p_k

    if not out.why:
        out.at_pre_look = True
    logs.append(
        f"route: demo corridor ({cname}): {arc * 100:.0f} cm ({m} demo + {n_leg} leg knots, "
        f"turning {ang:.0f} deg)" + (f": {out.why}" if out.why else "")
    )
    return out, knots, logs


def _plan_procedural_ik(lv, T_cam_G, T_G_cam, q0, T_pre, out, checkpoint, elbow_out: bool = False):
    """2-stage smooth procedural move-out:
    1) Joint-space glide q0 -> PROC_CLEAR_Q (clears the user's forearm/armrest cleanly).
    2) Tangent-continuous cubic Bezier from T_clear through a fridge-front staging point directly
       into T_pre (straight +x entry, zero rightward swing), solved with an elbow-out null-space
       pole vector (PROC_COMFORT_Q).
    """
    logs: list[str] = []
    q_c = q0 + _wrapped(PROC_CLEAR_Q - q0)
    u1 = np.linspace(0.0, 1.0, 17)
    q_seg1 = q0[None] + np.outer(u1, q_c - q0)
    pts1 = (lv.cameras(q_seg1) @ T_cam_G)[:, :3, 3]
    s1 = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts1, axis=0), axis=1))]
    knots = [(float(s1[i]), q_seg1[i].copy()) for i in range(len(q_seg1))]

    T_c = lv.cameras(q_c[None])[0] @ T_cam_G
    p_c, R_c = T_c[:3, 3], T_c[:3, :3]
    p_t, R_t = T_pre[:3, 3], T_pre[:3, :3]
    t_c = pts1[-1] - pts1[-2]
    t_c = t_c / max(float(np.linalg.norm(t_c)), 1e-6)
    span = float(np.linalg.norm(p_t - p_c))
    p1 = p_c + 0.35 * span * t_c
    # Staging point directly ahead of T_pre so the entry tangent is straight along +x; keep z just
    # 1 cm over T_pre (floor 0.32 m to stay off J4's -141.4 deg limit on mid-shelf cups) without
    # the old +4 cm / 0.40 m hump that hid mid-shelf items behind the upper shelf during approach.
    d_stage = min(0.18, 0.35 * max(0.05, float(p_t[0] - p_c[0])))
    p2 = np.array([p_t[0] - d_stage, p_t[1], max(p_t[2] + 0.01, 0.32)])
    R_mid = rolled(R_c)
    slerp1 = Slerp([0.0, 1.0], Rotation.from_matrix([R_c, R_mid]))
    slerp2 = Slerp([0.0, 1.0], Rotation.from_matrix([R_mid, R_t]))

    poly = (
        float(np.linalg.norm(p1 - p_c))
        + float(np.linalg.norm(p2 - p1))
        + float(np.linalg.norm(p_t - p2))
    )
    ang = math.degrees(Rotation.from_matrix(R_c.T @ R_t).magnitude())
    n2 = max(14, int(math.ceil(poly / FREE_KNOT_M)), int(math.ceil(ang / 3.0)))
    q_comfort = q_c + _wrapped(PROC_COMFORT_Q - q_c)
    if elbow_out:
        q_comfort = q_comfort.copy()
        q_comfort[0] = max(float(q_comfort[0]), PROC_ELBOW_OUT_J1)
    rest_gain = PROC_ELBOW_OUT_GAIN if elbow_out else PROC_REST_GAIN
    has_chain = (
        hasattr(lv, "chain")
        and hasattr(lv, "T_ee_cam")
        and "goal" not in getattr(lv, "__dict__", {})
    )

    q, prev_p, arc = q_c.copy(), p_c, float(s1[-1])
    for k in range(1, n2 + 1):
        checkpoint()
        u = k / n2
        b0 = (1.0 - u) ** 3
        b1 = 3.0 * (1.0 - u) ** 2 * u
        b2 = 3.0 * (1.0 - u) * u * u
        b3 = u**3
        p_k = b0 * p_c + b1 * p1 + b2 * p2 + b3 * p_t
        if u <= 0.35:
            R_k = slerp1(u / 0.35).as_matrix()
        else:
            w = min(1.0, (u - 0.35) / 0.60)
            R_k = slerp2(3.0 * w * w - 2.0 * w * w * w).as_matrix()
        T_k = geo.make_transform(R_k, p_k) @ T_G_cam
        if has_chain:
            q_rest = (1.0 - u) * q_c + u * q_comfort
            got_q, gwhy = lv.chain.ik(T_k, q, lv.T_ee_cam, q_rest=q_rest, rest_gain=rest_gain)
        else:
            got_q, gwhy = lv.goal(T_k, q)
        if got_q is None:
            out.why = f"the procedural route: no local IK {u:.0%} of the way ({gwhy})"
            break
        got_q = q + _wrapped(np.asarray(got_q, dtype=float) - q)
        jump = np.abs(got_q - q)
        if math.degrees(float(jump.max())) > DIRECT_KNOT_JUMP_DEG:
            out.why = (
                f"the procedural route: J{int(jump.argmax()) + 1} jumps "
                f"{math.degrees(float(jump.max())):.0f} deg {u:.0%} of the way"
            )
            break
        arc += float(np.linalg.norm(p_k - prev_p))
        knots.append((arc, got_q))
        q, prev_p = got_q, p_k

    if not out.why:
        out.at_pre_look = True
    logs.append(
        f"route: procedural staged Bezier: {arc * 100:.0f} cm ({n2} knots, turning {ang:.0f} deg)"
        + (f": {out.why}" if out.why else "")
    )
    return out, knots, logs


def _plan_ik(lv, T_cam_G, q0, T_B_S, T_pre_S, fwd_S, checkpoint, var: Variant):
    """Pure-NumPy IK phase of plan() (no ROS, no PyBullet, no logging): safe to run in a forked
    child process off the node's GIL. Returns (Route, knots, log_lines)."""
    logs: list[str] = []
    lead, level_from, roll_span = var.lead_m, var.level_from, var.roll_span
    q0 = np.asarray(q0, dtype=float)
    T_cam_G = np.asarray(T_cam_G, dtype=float)
    T_G_cam = geo.invert_transform(T_cam_G)
    T_pre = np.asarray(T_B_S, dtype=float) @ np.asarray(T_pre_S, dtype=float)
    p_t = T_pre[:3, 3]
    T_look = lv.cameras(q0[None])[0] @ T_cam_G
    path_q = body_layers.unwrap(np.asarray(DIRECT_PATH_Q, dtype=float))
    tools = lv.cameras(path_q) @ T_cam_G
    fwd_B = np.asarray(T_B_S, dtype=float)[:3, :3] @ np.asarray(fwd_S, dtype=float)
    reach_x = (
        COMFORT_REACH_X_M if var.demo else min(float(tools[-1, 0, 3]) + lead, COMFORT_REACH_X_M)
    )
    excess = (float(p_t[0]) - reach_x) / max(float(fwd_B[0]), 0.5)
    out = Route(q0=q0, excess_m=excess, variant=var.name)
    if excess > DIRECT_DRIVE_MIN_M:
        out.why = (
            f"the pre-look pose is {excess * 100:.0f} cm past the guided route's reach: the "
            f"chair drives in first"
        )
        return out, [], logs
    if var.demo:
        return _plan_demo_ik(lv, T_cam_G, T_G_cam, q0, T_pre, out, checkpoint)
    if var.procedural:
        return _plan_procedural_ik(
            lv, T_cam_G, T_G_cam, q0, T_pre, out, checkpoint, elbow_out=var.elbow_out
        )
    # run 11 (Alex): the guided path is the way there, not the grasp (its end sagged onto the
    # shelf in float: the can taken at its foot twisted and fell): it stops short of the pose
    m = max(1, int(np.sum(tools[:, 0, 3] <= p_t[0] - lead)))
    pts = np.vstack([T_look[:3, 3], tools[:m, :3, 3]])
    s_all = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    total = float(s_all[-1])
    pq = np.vstack([q0, path_q[:m]])  # the guided joints at pts

    def pq_at(sk):
        return np.array([np.interp(sk, s_all, pq[:, i]) for i in range(pq.shape[1])])

    # run 8: levelling the pitch too took the elbow onto the lap; Alex's twisted wrist is its
    # roll. Up to DIRECT_LEVEL_FROM of the way the guided path's own joints; from there the guided
    # tool's orientation rolled level over the next DIRECT_ROLL_SPAN of the rest, the chain's
    # local IK every FREE_KNOT_M seeded on the guided joints' own step
    j = max(1, min(int(np.searchsorted(s_all, level_from * total)), m))
    knots = [(0.0, q0.copy())]
    for i in range(1, j + 1):
        prev = knots[-1][1]
        knots.append((float(s_all[i]), prev + _wrapped(np.asarray(pq[i]) - prev)))
    q = knots[-1][1].copy()
    s0 = float(s_all[j])
    # Blend lateral y smoothly onto the target (eliminates the rightward swing & left veer) and
    # only lift z upward for higher shelves (never pulling z down early toward the lap/singularity).
    dyz = (
        np.array([0.0, p_t[1] - pts[-1, 1], max(0.0, p_t[2] - pts[-1, 2])])
        if var.aim
        else np.zeros(3)
    )
    span_m = math.hypot(total - s0, float(np.linalg.norm(dyz))) if var.aim else (total - s0)
    n_k = max(2, int(math.ceil(span_m / FREE_KNOT_M)))
    prev_p = (lv.cameras(q[None])[0] @ T_cam_G)[:3, 3]
    arc = s0
    sp = s0
    for k in range(1, n_k + 1):
        checkpoint()
        u = k / n_k
        sk = s0 + (total - s0) * u
        p_k = np.array([np.interp(sk, s_all, pts[:, jj]) for jj in range(3)])
        if var.aim:
            w = 3.0 * u * u - 2.0 * u * u * u
            p_k = p_k + w * dyz
        R_p = (lv.cameras(pq_at(sk)[None])[0] @ T_cam_G)[:3, :3]
        f = min(1.0, (sk - s0) / max(1e-6, (total - s0) * roll_span))
        R_k = Slerp([0.0, 1.0], Rotation.from_matrix([R_p, rolled(R_p)]))(f).as_matrix()
        seed = q + (pq_at(sk) - pq_at(sp))
        got_q, gwhy = lv.goal(geo.make_transform(R_k, p_k) @ T_G_cam, seed)
        if got_q is None:
            out.why = f"the guided route: no local IK {sk / total:.0%} of the way ({gwhy})"
            break
        got_q = q + _wrapped(np.asarray(got_q, dtype=float) - q)
        jump = np.abs(got_q - q)
        if math.degrees(float(jump.max())) > DIRECT_KNOT_JUMP_DEG:
            out.why = (
                f"the guided route: J{int(jump.argmax()) + 1} jumps "
                f"{math.degrees(float(jump.max())):.0f} deg {sk / total:.0%} of the way"
            )
            break
        arc = arc + float(np.linalg.norm(p_k - prev_p)) if var.aim else sk
        knots.append((arc, got_q))
        q, sp, prev_p = got_q, sk, p_k
    end_s = arc if var.aim else total
    logs.append(
        f"route: the {'aimed' if var.aim else 'guided'} route, level: {end_s * 100:.0f} cm through "
        f"{m} of its {len(path_q)} knots" + (f": {out.why}" if out.why else "")
    )
    if out.why:
        return out, knots, logs
    # Alex 12-09 ("why does the IK take so long? just use stream velocity"): on to the pre-look
    # pose itself, the chain's local IK every KNOT_M, the orientation turned to its own. No leg (no
    # IK, a flip): the route ends where the guided route does (the strategy's own search from there)
    T_last = lv.cameras(q[None])[0] @ T_cam_G
    L = float(np.linalg.norm(T_pre[:3, 3] - T_last[:3, 3]))
    ang = math.degrees(Rotation.from_matrix(T_last[:3, :3].T @ T_pre[:3, :3]).magnitude())
    n_l = max(2, int(math.ceil(L / KNOT_M)), int(math.ceil(ang / 3.0)))
    slerp = Slerp([0.0, 1.0], Rotation.from_matrix([T_last[:3, :3], T_pre[:3, :3]]))
    leg, qq = [], q.copy()
    for k in range(1, n_l + 1):
        checkpoint()
        f = k / n_l
        p_k = T_last[:3, 3] + f * (T_pre[:3, 3] - T_last[:3, 3])
        got_q, gwhy = lv.goal(geo.make_transform(slerp(f).as_matrix(), p_k) @ T_G_cam, qq)
        if got_q is None:
            out.leg_why = f"no local IK {f:.0%} of the way ({gwhy})"
            break
        got_q = qq + _wrapped(np.asarray(got_q, dtype=float) - qq)
        jump = float(np.max(np.abs(got_q - qq)))
        if math.degrees(jump) > DIRECT_KNOT_JUMP_DEG:
            out.leg_why = f"a joint jumps {math.degrees(jump):.0f} deg {f:.0%} of the way"
            break
        leg.append((end_s + L * f, got_q))
        qq = got_q
    if out.leg_why:
        logs.append(
            f"route: no leg to the pre-look pose ({out.leg_why}): it ends at the guided route's"
        )
    else:
        ang = math.degrees(Rotation.from_matrix(T_last[:3, :3].T @ T_pre[:3, :3]).magnitude())
        logs.append(
            f"route: on {L * 100:.1f} cm to the pre-look pose, the gripper turning {ang:.0f} deg"
        )
        knots += leg
        out.at_pre_look = True
    return out, knots, logs


def plan(
    lv,
    T_cam_G,
    q0,
    T_B_S,
    T_pre_S,
    fwd_S,
    checkpoint=lambda: None,
    log=lambda s: None,
    pace: Pace | None = None,
    variant: Variant | None = None,
    fork: bool = False,
):
    """The route from joints q0 to the tool pose T_pre_S (arm_mount; module docstring). `lv`: the
    arm chain (level.Level; its "camera" T_cam_G from the tool), T_B_S: arm_mount in the chain's
    base frame, fwd_S the chair's forward axis in arm_mount; `pace` its tool speeds (Pace()'s by
    default); `variant` how the guided route is followed (VARIANTS[0] by default); `fork`: run
    the pure-NumPy IK phase in a forked child off the ROS node's GIL (fridge_hook PR #162). Pure:
    nothing moves, nothing is checked against the body (RouteCache does that)."""
    from .base_follow import paced_path

    var = VARIANTS[0] if variant is None else variant
    t0 = time.monotonic()
    use_fork = (
        fork
        and hasattr(os, "fork")
        and type(lv).__name__ == "Level"
        and "goal" not in getattr(lv, "__dict__", {})
    )
    if use_fork:
        try:
            out, knots, logs = forked.run(
                lambda: _plan_ik(lv, T_cam_G, q0, T_B_S, T_pre_S, fwd_S, lambda: None, var),
                poll=checkpoint,
            )
        except forked.NoAnswer as exc:
            log(f"route: forked IK fallback ({exc})")
            out, knots, logs = _plan_ik(lv, T_cam_G, q0, T_B_S, T_pre_S, fwd_S, checkpoint, var)
    else:
        out, knots, logs = _plan_ik(lv, T_cam_G, q0, T_B_S, T_pre_S, fwd_S, checkpoint, var)
    for line in logs:
        log(line)
    if out.why:
        out.seconds = time.monotonic() - t0
        return out
    T_cam_G = np.asarray(T_cam_G, dtype=float)
    # paced knot by knot (offline: one uniform pace stretched it all to 54 s for its two fast
    # knots by the wrist's singularity): each stretch the time its slower limit needs; then
    # trapezoidal (paced_path: each stretch at its limits, not min-jerk's 1/1.875 of them)
    a_k = np.array([k[0] for k in knots])
    q_k = body_layers.unwrap(np.array([k[1] for k in knots]))
    pace = Pace() if pace is None else pace
    v_k, w_k = pace.limits(q_k, a_k, checkpoint=checkpoint)
    dt_k = np.maximum(
        np.diff(a_k) / v_k,
        np.max(np.abs(np.diff(q_k, axis=0)), axis=1) / w_k,
    )
    u_k = np.r_[0.0, np.cumsum(dt_k)]
    out.path = paced_path(q_k, u_k)
    log(
        f"route: paced at {pace.v_slow:.2f} m/s, up to {float(v_k.max()):.2f} clear of the user "
        f"(approach_route_fast_mps {pace.v_fast:.2f}), {NEAR_ITEM_MPS:.2f} the last "
        f"{NEAR_ITEM_M * 100:.0f} cm, joints at most {pace.w_slow:g} rad/s, up to "
        f"{float(w_k.max()):.2f} clear of the user: "
        f"{out.path.t[-1]:.1f} s"
    )
    out.knots, out.length_m = knots, float(a_k[-1])
    out.T_end = lv.cameras(q_k[-1:])[0] @ T_cam_G
    out.seconds = time.monotonic() - t0
    return out


LEG_MAX_M = 0.15  # leg(): a shift this long at most (the chair's Adjust: 5-10 cm)


def leg(lv, T_cam_G, q0, T_B_S, T_pre_S, checkpoint=lambda: None):
    """(JointPath or None, why) from joints q0 to the tool pose T_pre_S (arm_mount) in a straight
    line, the orientation turned to its own: the chain's local IK every KNOT_M (plan's leg onto
    the pre-look), paced as the route's last NEAR_ITEM_M (the tool at most NEAR_ITEM_MPS, every
    joint at most JOINT_SPEED_RAD_S, trapezoidal). Pure: nothing moves, nothing body-checked. For
    a short shift (the chair's Adjust moved the item): no cuRobo, no IK search (reviewer 12-09:
    the can's 9.8 s pre-grasp search after an Adjust)."""
    from .base_follow import paced_path

    q0 = np.asarray(q0, dtype=float)
    T_cam_G = np.asarray(T_cam_G, dtype=float)
    T_G_cam = geo.invert_transform(T_cam_G)
    T_pre = np.asarray(T_B_S, dtype=float) @ np.asarray(T_pre_S, dtype=float)
    T0 = lv.cameras(q0[None])[0] @ T_cam_G
    L = float(np.linalg.norm(T_pre[:3, 3] - T0[:3, 3]))
    if L > LEG_MAX_M:
        return None, f"{L * 100:.0f} cm to go, more than a leg's {LEG_MAX_M * 100:.0f}"
    n = max(2, int(math.ceil(L / KNOT_M)))
    slerp = Slerp([0.0, 1.0], Rotation.from_matrix([T0[:3, :3], T_pre[:3, :3]]))
    knots, qq = [(0.0, q0.copy())], q0.copy()
    for k in range(1, n + 1):
        checkpoint()
        f = k / n
        p_k = T0[:3, 3] + f * (T_pre[:3, 3] - T0[:3, 3])
        got_q, why = lv.goal(geo.make_transform(slerp(f).as_matrix(), p_k) @ T_G_cam, qq)
        if got_q is None:
            return None, f"no local IK {f:.0%} of the way ({why})"
        got_q = qq + _wrapped(np.asarray(got_q, dtype=float) - qq)
        if math.degrees(float(np.max(np.abs(got_q - qq)))) > DIRECT_KNOT_JUMP_DEG:
            return None, f"a joint jumps {f:.0%} of the way"
        knots.append((L * f, got_q))
        qq = got_q
    a_k = np.array([k[0] for k in knots])
    q_k = body_layers.unwrap(np.array([k[1] for k in knots]))
    dt_k = np.maximum(np.diff(a_k) / NEAR_ITEM_MPS,
                      np.max(np.abs(np.diff(q_k, axis=0)), axis=1) / JOINT_SPEED_RAD_S)  # fmt: skip
    if float(np.sum(dt_k)) <= 0.0:
        return None, "already there"
    return paced_path(q_k, np.r_[0.0, np.cumsum(dt_k)]), ""


def tool_pose(arm) -> np.ndarray:
    """The tool frame's pose (arm_mount) from the arm's /ee_state (the flange) and TOOL_Z."""
    import rammp_arm

    ee = arm.ee_state()
    R = Rotation.from_quat(ee.orientation).as_matrix()
    p = np.asarray(ee.position, dtype=float) + R @ np.array([0.0, 0.0, rammp_arm.TOOL_Z])
    return geo.make_transform(R, p)


def at_pose(T_now, T_want) -> tuple[bool, float, float]:
    """(there, mm, deg): the tool pose T_now within AT_POSE_M and AT_POSE_DEG of T_want."""
    e_p = float(np.linalg.norm(np.asarray(T_now)[:3, 3] - np.asarray(T_want)[:3, 3]))
    e_r = math.degrees(
        Rotation.from_matrix(np.asarray(T_now)[:3, :3].T @ np.asarray(T_want)[:3, :3]).magnitude()
    )
    return e_p < AT_POSE_M and e_r < AT_POSE_DEG, e_p * 1000.0, e_r


class Preempted(RuntimeError):
    """The route cache's compute, given up for the item the user highlighted (RouteCache.prefer)."""


PAUSE_POLL_S = 0.05  # RouteCache's thread, paused: how often it looks for resume() or stop()


class RouteCache:
    """Every item's Route (module docstring). `compute(item) -> Route` (planned and checked: the
    pipeline's); start(items) computes them in a thread, the given order, except that prefer(item)
    (the item the shelf view highlights, at every change; a press) puts an item still waiting at
    the front and the thread gives up the item it is on, which goes back after it (reviewer 12-09:
    the cup and the container waited 2.7-4.2 s at the press for their turn; a route costs 1.4-2.8
    s on the robot); get(item) the cached one, or computes it now when the thread has not got to
    it. pause() (the pipeline's, from the Grab press until the grab ends: reviewer-9, the thread
    computed unused items for 8.4 s beside the warm and the UI) gives up the item it is on, back at
    the queue's head, and starts none until resume(). stop() ends the thread. The compute has no
    cancel of its own: it checks `stopped` and `preempted` (and raises, Preempted for the latter)
    between its knots."""

    def __init__(self, compute, log):
        self._compute, self._log = compute, log
        self._routes = {}
        self._lock = threading.Lock()
        self._busy = {}  # item_id -> threading.Event set when its compute ends
        self._queue = []  # the items the thread has still to compute, in its order
        self._on = None  # the item_id the thread computes
        self._preempt = threading.Event()  # set by prefer: the thread gives up _on
        self._stop = threading.Event()
        self._paused = threading.Event()  # pause(): the thread starts no item until resume()
        self._thread = None

    def stopped(self) -> bool:
        return self._stop.is_set()

    def preempted(self) -> bool:
        return self._preempt.is_set()

    def start(self, items) -> None:
        self.stop()
        self._stop = threading.Event()
        items = list(items)
        with self._lock:
            self._routes.clear()
            self._busy.clear()
            self._queue = list(items)
        if not items:
            return
        self._thread = threading.Thread(
            target=self._run, args=(len(items),), name="route_cache", daemon=True
        )
        self._thread.start()

    def prefer(self, item) -> None:
        """`item` next, if the thread has still to compute it (cheap: call it at every change)."""
        if item is None:
            return
        with self._lock:
            k = next((k for k, i in enumerate(self._queue) if i.item_id == item.item_id), None)
            if k is None:  # computed, being computed, or not ours
                return
            if k:
                self._queue.insert(0, self._queue.pop(k))
            if self._on is not None and self._on != item.item_id:
                self._preempt.set()

    def pause(self) -> None:
        """The thread off its item (given up: back at the queue's head) and idle until resume()."""
        with self._lock:
            self._paused.set()
            if self._on is not None:
                self._preempt.set()

    def resume(self) -> None:
        self._paused.clear()

    def paused(self) -> bool:
        return self._paused.is_set()

    def _run(self, n) -> None:
        t0 = time.monotonic()
        while not self._stop.is_set():
            with self._lock:
                if self._paused.is_set():
                    item = None
                elif not self._queue:
                    break
                else:
                    item = self._queue.pop(0)
                    self._on = item.item_id
                    self._preempt.clear()
            if item is None:
                self._stop.wait(PAUSE_POLL_S)
                continue
            self._one(item)
            with self._lock:
                self._on = None
        else:
            return
        self._log(f"route cache: {n} route(s) planned and checked in {time.monotonic() - t0:.1f} s")

    def _one(self, item):
        with self._lock:
            if item.item_id in self._routes:
                return self._routes[item.item_id]
            ev = self._busy.get(item.item_id)
            if ev is None:
                ev = self._busy[item.item_id] = threading.Event()
                mine = True
            else:
                mine = False
        if not mine:  # the other thread is on it: wait for its answer
            ev.wait()
            with self._lock:
                return self._routes.get(item.item_id)
        try:
            route = self._compute(item)
        except Preempted:
            with self._lock:  # back in the queue, after the one preferred (paused: first)
                paused = self._paused.is_set()
                self._queue.insert(0 if paused else min(1, len(self._queue)), item)
            self._log(
                f"route cache: {item.item_id} put back "
                + ("(paused for the grab)" if paused else "for the highlighted item")
            )
            route = None
        except Exception as exc:  # noqa: BLE001 -- the press computes it again and says why
            self._log(f"route cache: {item.item_id}: {exc!r}")
            route = None
        finally:
            with self._lock:
                self._busy.pop(item.item_id, None)
            ev.set()
        if route is not None:
            with self._lock:
                self._routes[item.item_id] = route
        return route

    def get(self, item):
        """(Route or None, how): the cached route, the one the thread is computing (waited for),
        or computed now."""
        with self._lock:
            route = self._routes.get(item.item_id)
            busy = item.item_id in self._busy
        if route is not None:
            return route, "cached"
        self.prefer(item)  # the thread off any other item: the press's compute has the CPU
        got = self._one(item)
        return got, "waited for" if busy else "planned at the press"

    def peek(self, item):
        with self._lock:
            return self._routes.get(item.item_id)

    def drop(self, item_id=None) -> None:
        """Forget one item's route (or all): the arm or the fridge moved since it was planned."""
        with self._lock:
            if item_id is None:
                self._routes.clear()
            else:
                self._routes.pop(item_id, None)

    def stop(self) -> None:
        self._stop.set()
        t, self._thread = self._thread, None
        if t is not None:
            t.join(timeout=5.0)
