"""Auto-back-out helper when a close-up wrist segmentation mask is clipped at the image edge."""

from __future__ import annotations

import functools
import math
import time

import numpy as np

from .. import body_layers
from ..obstacles import front_axes

MASK_EDGE_PX = 6
BACKOFF_STEP_M = 0.08
BACKOFF_MAX_STEPS = 3
BACKOFF_DURATION_S = 0.85
BACKOFF_SETTLE_S = 0.15
BACKOFF_MAX_STEP_DEG = 12.0
BACKOFF_MAX_JOINT_RAD_S = 0.65
BACKOFF_PLAN_MAX_DEG = 45.0


@functools.lru_cache(maxsize=4)
def _chain(urdf: str):
    from .. import kin

    return kin.Chain(urdf)


def _critical_exceptions() -> tuple[type[BaseException], ...]:
    out: list[type[BaseException]] = []
    try:
        from capability_engine import ArmError, Cancelled, EngineError

        out.extend([Cancelled, ArmError, EngineError])
    except Exception:  # noqa: BLE001 -- unit tests stub capability_engine
        pass
    return tuple(out)


def mask_clipped(mask, margin_px: int = MASK_EDGE_PX) -> list[str]:
    """Return image borders touched by a 2D mask within `margin_px` (empty list if cleanly inside)."""
    if mask is None:
        return []
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 2 or not m.any():
        return []
    h, w = m.shape
    k = max(1, min(int(margin_px), h // 4, w // 4))
    edges: list[str] = []
    if bool(m[:k, :].any()):
        edges.append("top")
    if bool(m[-k:, :].any()):
        edges.append("bottom")
    if bool(m[:, :k].any()):
        edges.append("left")
    if bool(m[:, -k:].any()):
        edges.append("right")
    return edges


def _wrapped(dq):
    dq = np.array(dq, dtype=float)
    c = list(body_layers.CONTINUOUS)
    dq[c] = (dq[c] + math.pi) % (2 * math.pi) - math.pi
    return dq


def _joint_names(arm) -> list[str]:
    names = getattr(arm, "_joints", None)
    if names:
        return list(names)
    try:
        import rammp_arm

        return list(rammp_arm.JOINTS)
    except Exception:  # noqa: BLE001
        return [f"arm_joint_{i}" for i in range(1, 8)]


def _min_jerk_points(q_knots: np.ndarray, duration_s: float) -> list[tuple]:
    """Sample a joint knot array with a C2 min-jerk time scaling (zero vel at both ends)."""
    q_knots = np.asarray(q_knots, dtype=float)
    n_k = len(q_knots)
    n_pts = max(12, int(round(duration_s / 0.02)) + 1)
    ts = np.linspace(0.0, float(duration_s), n_pts)
    u = ts / max(float(duration_s), 1e-6)
    s = 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5
    idx_k = np.linspace(0.0, 1.0, n_k)
    qs = np.column_stack([np.interp(s, idx_k, q_knots[:, j]) for j in range(q_knots.shape[1])])
    qds = np.gradient(qs, ts, axis=0)
    qds[0] = 0.0
    qds[-1] = 0.0
    return [(float(t), qs[i].tolist(), qds[i].tolist()) for i, t in enumerate(ts)]


def _local_backoff_knots(urdf: str, q0: np.ndarray, shift: np.ndarray) -> np.ndarray | None:
    chain = _chain(urdf)
    T0 = np.asarray(chain.fk(q0), dtype=float)
    if T0.ndim == 3:
        T0 = T0[0]
    n_steps = 10
    q = q0.copy()
    qs = [q.copy()]
    for i in range(1, n_steps + 1):
        T_k = T0.copy()
        T_k[:3, 3] = T0[:3, 3] + (i / n_steps) * shift
        got, _why = chain.ik(T_k, q, np.eye(4), q_rest=q0, rest_gain=0.05)
        if got is None:
            return None
        got = q + _wrapped(np.asarray(got, dtype=float) - q)
        if math.degrees(float(np.max(np.abs(got - q)))) > BACKOFF_MAX_STEP_DEG:
            return None
        qs.append(got)
        q = got
    return np.asarray(qs, dtype=float)


def step_back_ee(
    arm,
    front,
    step_m: float = BACKOFF_STEP_M,
    ctx=None,
    log=lambda s: None,
    urdf: str | None = None,
    duration_s: float | None = None,
    label: str | None = None,
    settle: bool = True,
) -> bool:
    """Move the EE straight along -front normal by `step_m` (negative = creep forward toward item),
    body-checked via GuardedArm.execute_joint_trajectory. Returns True if moved, False if
    refused/unavailable. Always propagates Cancelled / ArmError / EngineError and driver aborts."""
    if ctx is not None:
        ctx.checkpoint()
    critical = _critical_exceptions()
    n = front_axes(front)[0]
    shift = -float(step_m) * n
    try:
        q0 = np.asarray(arm.raw_joints(), dtype=float)
    except Exception as exc:  # noqa: BLE001
        if critical and isinstance(exc, critical):
            raise
        log(f"grab: backoff skipped (could not read joints: {exc!r})")
        return False

    pts = None
    speed_scale = 1.0
    if urdf:
        try:
            q_knots = _local_backoff_knots(urdf, q0, shift)
            if q_knots is not None:
                max_dq = float(np.max(np.abs(q_knots[-1] - q_knots[0])))
                base_dur = BACKOFF_DURATION_S if duration_s is None else float(duration_s)
                dur = max(base_dur, 1.875 * max_dq / BACKOFF_MAX_JOINT_RAD_S)
                pts = _min_jerk_points(q_knots, dur)
        except Exception as exc:  # noqa: BLE001
            if critical and isinstance(exc, critical):
                raise
            log(f"grab: backoff local IK failed ({exc!r}); trying planner")

    if pts is None and hasattr(arm, "plan_to_pose") and hasattr(arm, "get_state"):
        try:
            st = arm.get_state()
            ee_pos = np.asarray(st["ee_pos"], dtype=float)
            p0 = ee_pos[:3]
            quat = st.get("ee_quat")
            if quat is None and len(ee_pos) >= 7:
                quat = ee_pos[3:7].tolist()
            if quat is not None:
                plan = arm.plan_to_pose((p0 + shift).tolist(), list(quat), q0.tolist())
                if getattr(plan, "success", False) and len(getattr(plan, "q", ())):
                    q_end = np.asarray(plan.q[-1], dtype=float)
                    max_deg = math.degrees(float(np.max(np.abs(_wrapped(q_end - q0)))))
                    if max_deg <= BACKOFF_PLAN_MAX_DEG:
                        pts = [
                            (float(t), qq, qd)
                            for t, qq, qd in zip(plan.t, plan.q, plan.qd, strict=True)
                        ]
                        speed_scale = float(getattr(arm, "_speed", None) or 0.3)
        except Exception as exc:  # noqa: BLE001
            if critical and isinstance(exc, critical):
                raise
            log(f"grab: backoff plan_to_pose failed ({exc!r})")

    if not pts:
        log("grab: backoff could not find a straight back-out path")
        return False

    names = _joint_names(arm)
    if label is None:
        label = (
            f"grab: back EE {step_m * 100:.0f} cm (unclip mask)"
            if step_m >= 0.0
            else f"grab: creep in {-step_m * 100:.0f} cm (live YOLO)"
        )
    kw = {"speed_scale": speed_scale} if speed_scale != 1.0 else {}
    try:
        if hasattr(arm, "labelled"):
            with arm.labelled("line", label):
                res = arm.execute_joint_trajectory(names, pts, **kw)
        else:
            res = arm.execute_joint_trajectory(names, pts, **kw)
    except Exception as exc:  # noqa: BLE001
        if critical and isinstance(exc, critical):
            raise
        log(f"grab: backoff refused/failed ({exc!r})")
        return False

    code = getattr(res, "error_code", 0)
    if code != 0:
        from ..move_guard import REFUSED_CODE

        msg = getattr(res, "error_string", str(res))
        if code == REFUSED_CODE:
            log(f"grab: backoff refused ({msg})")
            return False
        raise RuntimeError(f"backoff trajectory aborted ({code}: {msg})")

    # Brief settle so the wrist camera delivers a fresh stationary frame (skip on creep-in)
    if settle:
        t_end = time.monotonic() + BACKOFF_SETTLE_S
        while time.monotonic() < t_end:
            if ctx is not None:
                ctx.checkpoint()
            time.sleep(0.02)
    return True


def step_in_ee(
    arm,
    front,
    step_m: float = 0.05,
    duration_s: float = 1.2,
    ctx=None,
    log=lambda s: None,
    urdf: str | None = None,
) -> bool:
    """Slowly creep the EE forward `step_m` along +front normal while continuous YOLO watches."""
    return step_back_ee(
        arm,
        front,
        -abs(float(step_m)),
        ctx=ctx,
        log=log,
        urdf=urdf,
        duration_s=duration_s,
        label=f"grab: creep in {abs(float(step_m)) * 100:.0f} cm (live YOLO)",
        settle=False,
    )
