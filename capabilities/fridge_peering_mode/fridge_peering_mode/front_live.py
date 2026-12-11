"""Live drive-up fridge model tracking & user confirmation (Alex 12-09).

Lets the user start `look_inside_fridge` while still driving up to the fridge:
  - The arm stays safely home and the wheelchair stays in ENABLED (full joystick driving).
  - A background worker runs FrontMeasure continuously (~1 Hz, never failing while driving up).
  - Between SAM 3 updates, the locked 3D fridge model is shifted at 20+ Hz by the live SE(2)
    odometry delta from SAM 3's capture timestamp so the 3D wireframe + FRIDGE CEILING stay glued
    to the real fridge on screen while driving and turning.
  - Once the user parks and taps "Model looks good", the node enters SHARED, skips re-measuring
    if the last lock was already stationary (0 s wait) or runs one quick stationary refine, and
    proceeds straight to Look-At & Scan.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

from .safe_cb import safe_callback

CONFIRM_BTN = {"button_id": "confirm", "label": "Confirm"}
CANCEL_BTN = {"button_id": "exit", "label": "Cancel"}
STOP_BTN = {"button_id": "stop", "label": "Stop"}

STILL_LIN_MPS = 0.03  # chair considered still below this linear speed
STILL_ANG_RADPS = 0.05  # ... and below this yaw rate
# Reuse the user-confirmed odom-shifted lock with 0 s refine when parked and odom drift is small
# (snorlax 12-10: 13.8 cm / 0.3 deg straight roll was triggering a redundant 5.1 s SAM 3 scan).
SETTLED_MOVE_M = 0.18
SETTLED_YAW_DEG = 3.0
SETTLED_AGE_S = 6.0
LOOP_DT_S = 0.05  # 20 Hz UI + odom projection refresh
RETRY_SLEEP_S = 0.25  # pause between failed FrontMeasure retries while driving up
PANEL_REFRESH_S = 1.5


@dataclass(frozen=True)
class OdomPose:
    stamp_ns: int
    x: float
    y: float
    yaw: float
    v_lin: float = 0.0
    v_ang: float = 0.0

    @property
    def moving(self) -> bool:
        return abs(self.v_lin) > STILL_LIN_MPS or abs(self.v_ang) > STILL_ANG_RADPS


def _wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _yaw_from_quat(q) -> float:
    x, y, z, w = float(q.x), float(q.y), float(q.z), float(q.w)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def odom_moved(a: OdomPose | None, b: OdomPose | None) -> tuple[float, float]:
    """(linear displacement m, absolute yaw change deg) between two odom poses."""
    if a is None or b is None:
        return math.inf, math.inf
    dist = math.hypot(b.x - a.x, b.y - a.y)
    dyaw = abs(math.degrees(_wrap_pi(b.yaw - a.yaw)))
    return dist, dyaw


def shift_front_odom(
    front: dict,
    odom_cap: OdomPose | None,
    odom_now: OdomPose | None,
    T_S_base: np.ndarray | None = None,
) -> dict:
    """Shift a fridge front dict (in arm_mount) from the robot's odom pose at capture
    (`odom_cap`) to its current odom pose (`odom_now`). Uses `T_S_base` (4x4 base_link in
    arm_mount) when given so rotations pivot around base_link instead of arm_mount."""
    if front is None or odom_cap is None or odom_now is None:
        return front
    dx_w = odom_now.x - odom_cap.x
    dy_w = odom_now.y - odom_cap.y
    dh = _wrap_pi(odom_now.yaw - odom_cap.yaw)
    if abs(dx_w) < 1e-6 and abs(dy_w) < 1e-6 and abs(dh) < 1e-6:
        return front
    c0, s0 = math.cos(odom_cap.yaw), math.sin(odom_cap.yaw)
    # Robot displacement expressed in base_link at capture (+x forward, +y left)
    dx_b = c0 * dx_w + s0 * dy_w
    dy_b = -s0 * dx_w + c0 * dy_w
    ch, sh = math.cos(-dh), math.sin(-dh)
    Rz = np.array([[ch, -sh, 0.0], [sh, ch, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    d_body = np.array([dx_b, dy_b, 0.0], dtype=float)
    if T_S_base is not None:
        T_Sb = np.asarray(T_S_base, dtype=float)
        R_Sb, p_Sb = T_Sb[:3, :3], T_Sb[:3, 3]
        R_bS = R_Sb.T
        o_b = R_bS @ (np.asarray(front["origin"], dtype=float) - p_Sb)
        o_now = R_Sb @ (Rz @ (o_b - d_body)) + p_Sb
        R_step = R_Sb @ Rz @ R_bS
        n_now = R_step @ np.asarray(front["normal"], dtype=float)
        R_now = R_step @ np.asarray(front["R"], dtype=float)
    else:
        o = np.asarray(front["origin"], dtype=float) - d_body
        o_now = Rz @ o
        n_now = Rz @ np.asarray(front["normal"], dtype=float)
        R_now = Rz @ np.asarray(front["R"], dtype=float)
    return {**front, "origin": o_now, "normal": n_now, "R": R_now}


class OdomBuffer:
    """Lightweight action-scoped /base/odom ring buffer (lookup latest or nearest to a stamp)."""

    def __init__(self, engine, topic: str, log) -> None:
        from nav_msgs.msg import Odometry
        from rclpy.qos import qos_profile_sensor_data

        self._lock = threading.Lock()
        self._buf: deque[OdomPose] = deque(maxlen=1000)
        engine.create_action_subscription(
            Odometry,
            topic,
            safe_callback(self._on_odom, log, "front_live.odom"),
            qos_profile_sensor_data,
        )

    def _on_odom(self, msg) -> None:
        st = msg.header.stamp
        stamp_ns = int(st.sec) * 1_000_000_000 + int(st.nanosec)
        p = msg.pose.pose.position
        yaw = _yaw_from_quat(msg.pose.pose.orientation)
        tw = msg.twist.twist
        pose = OdomPose(
            stamp_ns=stamp_ns,
            x=float(p.x),
            y=float(p.y),
            yaw=yaw,
            v_lin=math.hypot(float(tw.linear.x), float(tw.linear.y)),
            v_ang=float(tw.angular.z),
        )
        with self._lock:
            self._buf.append(pose)

    def latest(self) -> OdomPose | None:
        with self._lock:
            return self._buf[-1] if self._buf else None

    def at(self, stamp_ns: int | None, max_dt_s: float = 0.25) -> OdomPose | None:
        with self._lock:
            if not self._buf:
                return None
            if stamp_ns is None or stamp_ns <= 0:
                return self._buf[-1]
            best = min(self._buf, key=lambda o: abs(o.stamp_ns - stamp_ns))
            if abs(best.stamp_ns - stamp_ns) > max_dt_s * 1e9:
                return None
            return best


def run_drive_confirm(
    *,
    ctx,
    ui,
    feed,
    axes,
    odom,
    measure_once,
    enter_base,
    log,
    prior_front=None,
    T_S_base=None,
    stop_ev: threading.Event | None = None,
    ui_button_poll=lambda: None,
    lateral_target_m: float = 0.0,
    lateral_tol_m: float = 0.08,
    clock=time.monotonic,
    sleep=time.sleep,
) -> tuple[dict | None, dict | None]:
    """Drive-up fridge model loop with live 20 Hz odom wireframe tracking and user confirmation.

    `measure_once(moving: bool) -> (front, report, stamp_ns)` runs one FrontMeasure tick and may
    raise Exception while the fridge isn't fully in view yet (retried silently).
    `enter_base()` puts the wheelchair into SHARED once the user taps "Model looks good".
    Returns `(front, report)` on confirmation, or `(None, None)` if the user pressed Cancel.
    """
    from .drive_guide import LateralTracker
    from .shelf_io import MODEL_TITLE

    ui.quiet()
    align = LateralTracker(target_m=lateral_target_m, tol_m=lateral_tol_m)
    lock = threading.Lock()
    measure_lock = threading.Lock()
    state = {
        "front": None,
        "report": None,
        "odom_cap": None,
        "stationary": False,
        "at": 0.0,
        "tries": 0,
        "last_err": "",
    }
    if stop_ev is None:
        stop_ev = threading.Event()

    def worker():
        while not stop_ev.is_set() and not ctx.cancelled():
            o_pre = odom.latest()
            is_moving = bool(o_pre is not None and o_pre.moving)
            try:
                with measure_lock:
                    if stop_ev.is_set() or ctx.cancelled():
                        return
                    front, report, stamp_ns = measure_once(moving=is_moving)
            except Exception as exc:  # noqa: BLE001 -- keep scanning while driving up
                with lock:
                    state["tries"] += 1
                    err = str(exc)
                    if err != state["last_err"]:
                        log.info(f"fridge model (drive-up): waiting ({err})")
                        state["last_err"] = err
                stop_ev.wait(RETRY_SLEEP_S)
                continue
            o_cap = odom.at(stamp_ns) or o_pre
            o_post = odom.latest()
            dist, dyaw = odom_moved(o_pre, o_post)
            stationary = (
                (not is_moving)
                and (o_pre is not None)
                and (dist < SETTLED_MOVE_M and dyaw < SETTLED_YAW_DEG)
            )
            with lock:
                state["front"] = front
                state["report"] = report
                state["odom_cap"] = o_cap
                state["stationary"] = stationary
                state["at"] = clock()
                state["tries"] += 1
                state["last_err"] = ""
            stop_ev.wait(0.15)

    th = threading.Thread(target=worker, name="front_live", daemon=True)
    th.start()

    last_panel = None
    last_panel_at = 0.0
    if prior_front is not None and feed is not None:
        feed.set_front(prior_front)

    def send_panel(msg: str, has_lock: bool):
        nonlocal last_panel, last_panel_at
        now = clock()
        key = (msg, has_lock)
        if key == last_panel and now - last_panel_at < PANEL_REFRESH_S:
            return
        btns = (CONFIRM_BTN, CANCEL_BTN, STOP_BTN) if has_lock else (CANCEL_BTN, STOP_BTN)
        ui.send(msg, buttons=btns, title=MODEL_TITLE)
        last_panel, last_panel_at = key, now

    confirmed = False
    try:
        while True:
            ctx.checkpoint()
            o_now = odom.latest()
            with lock:
                f_raw = state["front"]
                o_cap = state["odom_cap"]
            has_lock = f_raw is not None
            live_front = (
                shift_front_odom(f_raw, o_cap, o_now, T_S_base=T_S_base) if has_lock else None
            )

            if live_front is not None:
                if feed is not None:
                    feed.set_front(live_front)
                origin = np.asarray(live_front["origin"], dtype=float)
                d_m = float(origin @ axes[0])
                lat_axis = axes[1]
                if "R" in live_front and "normal" in live_front:
                    try:
                        from .obstacles import front_axes

                        _, lat_axis, _ = front_axes(live_front)
                    except Exception:  # noqa: BLE001 -- fall back to chair left axis
                        lat_axis = axes[1]
                lat_m = float(origin @ lat_axis)
                guide = align.update(lat_m, dist_m=d_m, title=MODEL_TITLE)
                if feed is not None and hasattr(feed, "set_guide"):
                    feed.set_guide(guide)
                    feed_msg = ""
                else:
                    feed_msg = guide.panel_text
                panel_msg = guide.panel_text
            else:
                if feed is not None and hasattr(feed, "set_guide"):
                    feed.set_guide(None)
                feed_msg = "Drive closer"
                panel_msg = "Drive up to fridge"

            if feed is not None:
                feed.say(feed_msg, title=MODEL_TITLE)
            send_panel(panel_msg, has_lock)

            # Poll UI panel buttons + standalone ~/ui_button
            btn = ui_button_poll()
            ev = ctx.poll_ui_event()
            if ev and ev.get("type") == "button":
                btn = str(ev.get("button_id") or "")
            if btn == "stop":
                ui._stop()
                ctx.checkpoint()
            elif btn == "exit":
                log.info("fridge model (drive-up): user cancelled before scan")
                return None, None
            elif btn in ("confirm", "grab") and has_lock:
                confirmed = True
                log.info("fridge model (drive-up): user confirmed model looks good")
                # Immediately replace the button panel (<50 ms) so nobody double-taps while
                # base SHARED engages and the arm starts moving.
                ui.send(
                    "Scanning…",
                    buttons=(STOP_BTN,),
                    title=MODEL_TITLE,
                )
                if feed is not None:
                    feed.say("Scanning…", title=MODEL_TITLE)
                break
            elif ev and ev.get("type") == "button":
                # Any button tap closes the UI bridge's RequestUserInput goal; re-send immediately
                last_panel = None
            sleep(LOOP_DT_S)
    finally:
        stop_ev.set()
        if feed is not None and hasattr(feed, "set_guide"):
            feed.set_guide(None)
        th.join(timeout=2.0)

    assert confirmed
    # Lock the wheelchair into SHARED now that the user confirmed the model
    enter_base()

    o_after = odom.latest()
    with lock:
        f_raw = state["front"]
        rep = state["report"]
        o_cap = state["odom_cap"]
        was_stat = state["stationary"]
        at = state["at"]

    live_front = shift_front_odom(f_raw, o_cap, o_after, T_S_base=T_S_base)
    dist, dyaw = odom_moved(o_cap, o_after)
    age = clock() - at
    parked = o_after is None or not o_after.moving
    already_settled = (
        age <= SETTLED_AGE_S
        and o_cap is not None
        and parked
        and dist < SETTLED_MOVE_M
        and dyaw < SETTLED_YAW_DEG
        and was_stat
    )
    if already_settled:
        log.info(
            f"fridge model (drive-up): using already-settled stationary lock "
            f"(age {age:.1f} s, shift {dist * 100:.1f} cm)"
        )
        if feed is not None:
            feed.set_front(live_front)
        return live_front, rep

    # User tapped while still rolling to a stop: do one fast stationary refine
    log.info(
        f"fridge model (drive-up): refining stationary model after park "
        f"(moved {dist * 100:.1f} cm / {dyaw:.1f} deg since lock)"
    )
    try:
        with measure_lock:
            front_ref, rep_ref, _ = measure_once(moving=False)
        if feed is not None:
            feed.set_front(front_ref)
        return front_ref, rep_ref
    except Exception as exc:  # noqa: BLE001 -- never fail after user confirmed the model
        log.warning(
            f"fridge model (drive-up): stationary refine warned ({exc}); keeping confirmed model"
        )
        if feed is not None:
            feed.set_front(live_front)
        return live_front, rep
