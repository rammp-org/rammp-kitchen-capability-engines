"""The wheelchair base in SHARED while an action runs, so the joystick moves the arm, not the chair.

The MIB (the base's board, RAMMP-mib-fw) drives the chair from the joystick in ENABLED. In SHARED
it drives only on TwistSetpoints and broadcasts the stick on /rammp/joystick/xy_twist instead:
this node reads it for the arm and sends no setpoint, so the chair stays still (the MIB stops it
300 ms after the last setpoint, and stays in SHARED).

Everything that changes the base goes through the engine's `self.base`
(capability_engine/base.py), with "base" in the engine's required_resources so the orchestrator
grants it. Nothing here calls /base/acquire_control, /base/release_control or
/base/revoke_control (AGENTS.md: capabilities never do).

  enter   self.base.request_mode("shared", base_profile): DriveCommand REQUEST_SHARED until
          MibStatus says SHARED (DISABLE first from AUTONOMOUS, or SHARED on another profile).
  check   still SHARED: MibStatus SHARED and fresh (base_status_timeout_s). Once it has left
          SHARED (a joystick touch, the e-stop, a fault) it stays lost for the run.
  exit    nothing to send: the engine's end_action() stops the base (zero twists) and, while the
          MIB is still in the SHARED this action asked for, DISABLEs it (IDLE). A stop, a cancel
          or a failure lands in IDLE: the user re-enables driving from the joystick.
  hand    shelf view's exit, once the arm is home and the stick has been centred: waits for the
  back    caller's ready() (the stick still centred), then self.base.request_mode("manual"):
          DISABLE, then ENABLE until ENABLED. The joystick drives again with no press on the HMI.
          The MIB does not check the stick on ENABLE (a held stick drives the chair at once), so
          nothing is asked for unless ready() and the action is not cancelled.

The MibStatus subscription (read only) is the node's, made once at startup: the MIB's docs found
subscriptions that are made and destroyed repeatedly sometimes never match. It is best effort (a
reliable subscriber never matches the MIB).
"""

from __future__ import annotations

import threading
import time

STATE_NAMES = {
    0: "INITIALIZING",
    1: "IDLE",
    2: "ENABLED",
    3: "ERROR",
    4: "AUTONOMOUS",
    5: "SHARED",
    6: "ESTOP",
    7: "PUSH_ASSIST",
}
PROFILE_NAMES = {0: "low", 1: "normal", 2: "high"}  # base_profile -> request_mode's profile


class SharedBase:
    def __init__(self, node, cfg):
        from rammp_base_interfaces.msg import MibStatus
        from rclpy.callback_groups import ReentrantCallbackGroup
        from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

        self._node, self._log = node, node.get_logger()
        self.MibStatus = MibStatus
        self.profile = int(cfg["base_profile"])
        self.status_timeout_s = float(cfg["base_status_timeout_s"])
        self._lock = threading.Lock()
        self.state = None  # MibStatus.system_state
        self.active_profile = None  # MibStatus.active_profile (its drive limits)
        self._status_at = 0.0
        self.error_message = ""
        self.held = False  # SHARED entered this run and not yet exited
        self.lost = ""  # why the base stopped being SHARED ("" = it has not)
        best_effort = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1
        )
        node.create_subscription(
            MibStatus,
            "/rammp/mib/status",
            self._on_status,
            best_effort,
            callback_group=ReentrantCallbackGroup(),
        )

    # ---------------------------------------------------------------- callbacks (never block)

    def _on_status(self, msg) -> None:
        with self._lock:
            if msg.system_state != self.state and self.state is not None:
                self._log.info(
                    f"base: {STATE_NAMES.get(self.state, self.state)} -> "
                    f"{STATE_NAMES.get(msg.system_state, msg.system_state)}"
                )
            self.state = msg.system_state
            self.active_profile = int(getattr(msg, "active_profile", 0))
            self._status_at = time.monotonic()
            self.error_message = msg.error_message
            if self.held and not self.lost:
                if msg.system_state != self.MibStatus.SYSTEM_STATE_SHARED:
                    self.lost = (
                        f"the base left SHARED ({STATE_NAMES.get(msg.system_state, '?')}: "
                        f"{msg.error_message})"
                    )

    # ---------------------------------------------------------------- the action's side

    def state_name(self) -> str:
        with self._lock:
            return STATE_NAMES.get(self.state, "no /rammp/mib/status")

    def enter(self, ctx) -> tuple[bool, str]:
        """(True, '') once self.base has the MIB in SHARED, else (False, why). Raises the engine's
        Cancelled once the action is cancelled."""
        from capability_engine.base import BaseError

        ctx.checkpoint()
        try:
            self._node.base.request_mode("shared", PROFILE_NAMES[self.profile])
        except BaseError as exc:
            return False, str(exc)
        with self._lock:
            self.held, self.lost = True, ""
        self._log.info("base: SHARED -- the joystick is the arm's, the chair stays still")
        return True, ""

    def check(self) -> str:
        """'' while the base is SHARED for this run, else why not."""
        with self._lock:
            if not self.held:
                return "the base is not held"
            if self.lost:
                return self.lost
            age = time.monotonic() - self._status_at
            if age > self.status_timeout_s:
                return f"no /rammp/mib/status for {age:.1f} s (> base_status_timeout_s)"
            if self.state != self.MibStatus.SYSTEM_STATE_SHARED:
                return f"the base is {STATE_NAMES.get(self.state, '?')}, not SHARED"
        return ""

    def exit(self) -> None:
        """Stop holding the base. The engine's end_action() stops it and DISABLEs it (IDLE) while
        it is still in this action's SHARED. Never raises."""
        with self._lock:
            was, self.held = self.held, False
        if was:
            self._log.info("base: let go; it goes to IDLE -- re-enable driving from the joystick")

    def hand_back(self, ready, cancelled, timeout_s: float) -> str:
        """Hand driving back: wait for `ready()` (the stick still centred), then
        self.base.request_mode("manual") (DISABLE, then ENABLE). Call only once the arm is home
        and the stick has been centred (R5). `cancelled()`: nothing is asked for once it is true.
        '' once ENABLED, else why not (the base is left SHARED or IDLE; the engine's end_action()
        DISABLEs a SHARED one, and the user re-enables driving from the joystick). Never raises."""
        self.exit()
        deadline = time.monotonic() + timeout_s
        while not ready():
            if cancelled():
                return self._not_handed_back("cancelled while waiting for a centred stick")
            if time.monotonic() > deadline:
                return self._not_handed_back(f"no centred stick within {timeout_s:g} s")
            time.sleep(0.05)
        if cancelled():
            return self._not_handed_back("cancelled before ENABLE")
        try:
            self._node.base.request_mode("manual")
        except Exception as exc:  # noqa: BLE001 -- BaseError or Cancelled: the way out must not fail
            return self._not_handed_back(f"{type(exc).__name__}: {exc}")
        self._log.info("base: ENABLED -- the joystick drives the chair again")
        return ""

    def _not_handed_back(self, why: str) -> str:
        self._log.warning(f"base: not handed back: {why}")
        return why
