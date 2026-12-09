"""The wheelchair base in SHARED while an action runs, so the joystick moves the arm, not the chair.

The MIB (the base's board, RAMMP-mib-fw) drives the chair from the joystick in ENABLED. In SHARED
it drives only on the token holder's TwistSetpoint and broadcasts the stick on
/rammp/joystick/xy_twist instead: this node reads it for the arm and sends no setpoint, so the
chair stays still (the MIB stops it 300 ms after the last setpoint, and stays in SHARED).

  enter   /base/acquire_control (a token; seizes the base from another node), then DriveCommand
          REQUEST_SHARED on /rammp/drive_command, repeated every REPEAT_S until MibStatus says
          SHARED (the link is best effort), then no more: a later change of state is the MIB's
          decision. Already SHARED: the acquire alone makes it ours.
  check   still ours: MibStatus SHARED and fresh (base_status_timeout_s), and ControlStatus has
          not moved on (another node's grant, a revoke, the e-stop, our own exit).
  exit    /base/release_control (one reliable call: from SHARED it stops the chair and drops to
          IDLE), then DISABLE repeated until IDLE (at most DISABLE_TRIES). A stop, a cancel or a
          failure lands in IDLE: the user re-enables driving from the joystick. Never DISABLE
          unless SHARED was asked for (it would stop a user driving in ENABLED).
  hand    shelf view's exit, once the arm is home and the stick has been centred: exit, then
  back    from IDLE, DriveCommand ENABLE repeated until ENABLED (at most ENABLE_TRIES): the
          joystick drives again with no press on the HMI. The MIB does not check the stick on
          ENABLE (a held stick drives the chair at once), so ENABLE waits for the caller's
          ready() and is never sent once the action is cancelled.

Every endpoint is the node's, made once at startup: the MIB's docs found subscriptions that are
made and destroyed repeatedly sometimes never match. MibStatus and DriveCommand are best effort
(a reliable subscriber never matches the MIB); ControlStatus and the services are reliable.
"""

from __future__ import annotations

import threading
import time

from .safe_cb import safe_callback

REPEAT_S = 0.5  # DriveCommand repeat period (MibStatus ticks every 500 ms)
CALL_TIMEOUT_S = 3.0
SERVICE_WAIT_S = 2.0
DISABLE_TRIES = 10  # DISABLE repeats on the way out, then no more (the release stopped it)
ENABLE_TRIES = 10  # ENABLE repeats on a hand-back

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


class SharedBase:
    def __init__(self, node, cfg):
        from rammp_base_interfaces.msg import DriveCommand, MibStatus
        from rammp_common_interfaces.msg import ControlStatus
        from rammp_common_interfaces.srv import AcquireControl, ReleaseControl
        from rclpy.callback_groups import ReentrantCallbackGroup
        from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

        self._node, self._log = node, node.get_logger()
        self.DriveCommand, self.MibStatus = DriveCommand, MibStatus
        self._Acquire, self._Release = AcquireControl, ReleaseControl
        self.owner_id = cfg["base_owner_id"]
        self.profile = int(cfg["base_profile"])
        self.status_timeout_s = float(cfg["base_status_timeout_s"])
        self._lock = threading.Lock()
        self.state = None  # MibStatus.system_state
        self.active_profile = None  # MibStatus.active_profile (its drive limits)
        self._status_at = 0.0
        self.error_message = ""
        self.token = None  # held only while the base is ours
        self.generation = None
        self.lost = ""  # why the base stopped being ours ("" = it has not)
        self._wanted = None  # (request, the state that answers it, tries left or None)
        self._asked_shared = False
        best_effort = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1
        )
        group = ReentrantCallbackGroup()
        node.create_subscription(
            MibStatus,
            "/rammp/mib/status",
            safe_callback(self._on_status, self._log, "base.mib_status"),
            best_effort,
            callback_group=group,
        )
        node.create_subscription(
            ControlStatus,
            "/base/control_status",
            safe_callback(self._on_control, self._log, "base.control_status"),
            10,
            callback_group=group,
        )
        self._drive_pub = node.create_publisher(DriveCommand, "/rammp/drive_command", best_effort)
        self._acquire = node.create_client(
            AcquireControl, "/base/acquire_control", callback_group=group
        )
        self._release = node.create_client(
            ReleaseControl, "/base/release_control", callback_group=group
        )
        node.create_timer(
            REPEAT_S,
            safe_callback(self._repeat, self._log, "base.repeat"),
            callback_group=group,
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
            if self.token is not None and self._asked_shared and self._wanted is None:
                if msg.system_state != self.MibStatus.SYSTEM_STATE_SHARED and not self.lost:
                    self.lost = (
                        f"the base left SHARED ({STATE_NAMES.get(msg.system_state, '?')}: "
                        f"{msg.error_message})"
                    )

    def _on_control(self, msg) -> None:
        with self._lock:
            if self.token is None or self.generation is None:
                return
            gen = int(msg.generation)
            if gen < self.generation:
                return  # sent before our grant
            if gen > self.generation:
                self.lost = f"another grant took the base (owner {msg.owner_id!r})"
            elif not msg.owned or msg.owner_id != self.owner_id:
                self.lost = "the base was released or revoked" + (
                    " (e-stop)" if msg.estopped else ""
                )

    def _repeat(self) -> None:
        with self._lock:
            wanted, state = self._wanted, self.state
            if wanted is None:
                return
            request, answer, tries = wanted
            if state == answer:
                self._wanted = None  # answered: a later change is the MIB's decision
                return
            if tries is not None:
                if tries <= 0:
                    self._wanted = None
                    return
                self._wanted = (request, answer, tries - 1)
        self._drive_pub.publish(
            self.DriveCommand(request=request, profile=self.profile, push_assist=False)
        )

    # ---------------------------------------------------------------- the action's side

    def _call(self, client, request):
        if not client.wait_for_service(timeout_sec=SERVICE_WAIT_S):
            return None, f"no {client.srv_name} (is the MIB on the network?)"
        done, fut = threading.Event(), client.call_async(request)
        fut.add_done_callback(safe_callback(lambda _: done.set(), self._log, "base.srv_done"))
        if not done.wait(CALL_TIMEOUT_S):
            return None, f"{client.srv_name} did not answer in {CALL_TIMEOUT_S:g} s"
        return fut.result(), ""

    def state_name(self) -> str:
        with self._lock:
            return STATE_NAMES.get(self.state, "no /rammp/mib/status")

    def enter(self, ctx, timeout_s: float):
        """(True, '') once the base is SHARED and ours, else (False, why), released again."""
        res, why = self._call(self._acquire, self._Acquire.Request(owner_id=self.owner_id))
        if res is None:
            return False, why
        if not res.accepted:
            return False, f"/base/acquire_control refused: {res.message}"
        with self._lock:
            self.token = [int(b) for b in res.token]  # numpy uint8 -> plain ints
            self.generation = int(res.generation)
            self.lost = ""
            self._asked_shared = True
            shared = self.MibStatus.SYSTEM_STATE_SHARED
            if self.state != shared:
                self._wanted = (self.DriveCommand.REQUEST_SHARED, shared, None)
        self._log.info(f"base: acquired (generation {res.generation}); asking for SHARED")
        self._repeat()  # the first request now, not REPEAT_S later
        deadline = time.monotonic() + timeout_s
        while True:
            with self._lock:
                ok = self.state == self.MibStatus.SYSTEM_STATE_SHARED and self.token is not None
                if ok:
                    self._wanted = None
            if ok:
                self._log.info("base: SHARED -- the joystick is the arm's, the chair stays still")
                return True, ""
            if time.monotonic() > deadline:
                why = (
                    f"the base did not enter SHARED within {timeout_s:g} s (it is "
                    f"{self.state_name()}: {self.error_message})"
                )
                self.exit()
                return False, why
            ctx.checkpoint()
            time.sleep(0.05)

    def check(self) -> str:
        """'' while the base is SHARED and ours, else why not."""
        with self._lock:
            if self.token is None:
                return "the base is not ours"
            if self.lost:
                return self.lost
            age = time.monotonic() - self._status_at
            if age > self.status_timeout_s:
                return f"no /rammp/mib/status for {age:.1f} s (> base_status_timeout_s)"
            if self.state != self.MibStatus.SYSTEM_STATE_SHARED:
                return f"the base is {STATE_NAMES.get(self.state, '?')}, not SHARED"
        return ""

    def exit(self) -> None:
        """Release the token and DISABLE (only if SHARED was asked for). Never raises."""
        with self._lock:
            token, asked = self.token, self._asked_shared
            self.token, self.generation, self._asked_shared = None, None, False
            self._wanted = None
        if token is not None:
            try:
                res, why = self._call(self._release, self._Release.Request(token=token))
                if res is None or not res.released:
                    self._log.warning(f"base: release: {why or res.message}")
            except Exception as exc:  # the way out must not fail
                self._log.warning(f"base: release failed ({exc})")
        if asked:
            with self._lock:
                idle = self.MibStatus.SYSTEM_STATE_IDLE
                if self.state != idle:
                    self._wanted = (self.DriveCommand.REQUEST_DISABLE, idle, DISABLE_TRIES)
            self._repeat()
            self._log.info("base: released; it goes to IDLE -- re-enable driving from the joystick")

    def hand_back(self, ready, cancelled, timeout_s: float) -> str:
        """Release the base (exit()), then ENABLE it from IDLE: the joystick drives the chair
        again. Call only once the arm is home and the stick has been centred (R5). `ready()`:
        whether the stick is still centred (ENABLE waits for it); `cancelled()`: nothing more is
        sent once it is true. '' once ENABLED, else why not (the base is left IDLE: the user
        re-enables driving from the joystick). Never raises."""
        S = self.MibStatus
        self.exit()
        deadline = time.monotonic() + timeout_s

        def wait_for(cond, what):
            while not cond():
                if cancelled():
                    return f"cancelled while waiting for {what}"
                if time.monotonic() > deadline:
                    return f"no {what} within {timeout_s:g} s (the base is {self.state_name()})"
                time.sleep(0.05)
            return ""

        why = wait_for(lambda: self.state == S.SYSTEM_STATE_IDLE, "IDLE") or wait_for(
            ready, "centred stick"
        )
        if why:
            self._log.warning(f"base: not handed back: {why}")
            return why
        with self._lock:
            self._wanted = (self.DriveCommand.REQUEST_ENABLE, S.SYSTEM_STATE_ENABLED, ENABLE_TRIES)
        self._repeat()
        why = wait_for(lambda: self.state == S.SYSTEM_STATE_ENABLED, "ENABLED")
        with self._lock:
            self._wanted = None
        if why:
            self._log.warning(f"base: not handed back: {why}")
            return why
        self._log.info("base: ENABLED -- the joystick drives the chair again")
        return ""
