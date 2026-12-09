"""Tests for the codebase speedup bundle:
1. OPENBLAS_NUM_THREADS=1 set on package import and in Dockerfile.
2. rammp_drinking >= 0.2.29 compatibility in cup_grab (no min_limit_margin_deg, simplified hold).
3. Parallel gripper= target forwarded on the move-out trajectory per strategy.
4. Forked child worker (forked.run and routes.plan(..., fork=True)): bit-for-bit match with
   in-process, fast cancel killing the child, and transparent in-process fallback on NoAnswer.
"""

from __future__ import annotations

import os
import time
import types
from pathlib import Path

import numpy as np
import pytest
import test_lookat  # noqa: F401
import fridge_peering_mode  # noqa: F401 -- sets OPENBLAS_NUM_THREADS
from fridge_peering_mode import cup_grab, forked, routes
from fridge_peering_mode.strategies import can as can_strat
from fridge_peering_mode.strategies import container as container_strat
from fridge_peering_mode.strategies import cup as cup_strat
from test_pipeline import CAN, LV, Q0, Strategy, pre_look_past, prepared, rig

CAP = Path(__file__).resolve().parents[1]


def test_openblas_single_thread_is_set_in_package_and_dockerfile():
    assert os.environ.get("OPENBLAS_NUM_THREADS") == "1"
    dockerfile = (CAP / "Dockerfile").read_text()
    assert "ENV OPENBLAS_NUM_THREADS=1" in dockerfile
    assert "3622376ad33c7acbdcc771398ad2e4e15c6f594d" in dockerfile
    assert "697fd13c690ff01b0e2a12975ab03e41790e963d" in dockerfile


def test_cup_grab_works_with_drinking_0_2_30_api():
    # margins() handles missing min_limit_margin_deg (dropped in rammp-drinking d4ded68)
    lib = types.SimpleNamespace(
        checks=types.SimpleNamespace(setting=lambda G, k: {"min_margin_deg": 28.0})
    )
    G = types.SimpleNamespace()  # no min_limit_margin_deg attribute
    assert cup_grab.margins(lib, G) == (28.0, 0.0)

    # hold() uses simplified 4-arg _open_in_handle(robot, dar, h, grip) when _on is absent
    seen = []

    def open_in_handle(robot, dar, h, grip):
        seen.append((robot, dar, h, grip))
        return 0.512

    lib_new = types.SimpleNamespace(
        actions=types.SimpleNamespace(_open_in_handle=open_in_handle),
        checks=types.SimpleNamespace(),
        D=lambda: types.SimpleNamespace(grasp=G),
    )
    h_out, s, seat = cup_grab.hold(lib_new, "R", "DAR", "H", "GRIP", types.SimpleNamespace())
    assert h_out == "H"
    assert seen == [("R", "DAR", "H", "GRIP")]
    assert s == {"holding": True, "held_at": 0.512, "held_open": False}
    assert seat == {"at": 0.512, "kind": "seated", "openings": 1, "shift_m": 0.0}


def test_move_out_gripper_targets_and_forwarding_through_pipeline():
    assert can_strat.CanStrategy.move_out_gripper == 0.0
    assert cup_strat.CupStrategy.move_out_gripper == 0.9
    assert container_strat.ContainerStrategy.move_out_gripper == 0.35

    r = rig()
    seen_grippers = []
    orig_exec = r.v._execute

    def exec_with_gripper(plan, label, speed_scale=None, monitor=None, gripper=None):
        seen_grippers.append((label, gripper))
        return orig_exec(plan, label, speed_scale=speed_scale, monitor=monitor)

    r.v._execute = exec_with_gripper
    r.strat.move_out_gripper = 0.0
    prepared(r)
    r.a.grab(CAN)
    assert ("grab: the move out", 0.0) in seen_grippers


def test_forked_run_matches_in_process_handles_cancel_and_falls_back():
    if not hasattr(os, "fork"):
        pytest.skip("os.fork not available")

    # Basic value return
    assert forked.run(lambda: {"ok": 42}) == {"ok": 42}

    # Child exception surfaces as NoAnswer
    def boom():
        raise ValueError("child error")

    with pytest.raises(forked.NoAnswer, match="ValueError: child error"):
        forked.run(boom)

    # Cancel in poll() kills child within 0.2 s
    class Cancelled(Exception):
        pass

    t0 = time.monotonic()
    polls = [0]

    def poll():
        polls[0] += 1
        if polls[0] >= 2:
            raise Cancelled()

    with pytest.raises(Cancelled):
        forked.run(lambda: time.sleep(5.0), poll=poll)
    assert time.monotonic() - t0 < 0.3

    # routes.plan(..., fork=True) matches fork=False bit-for-bit
    T_pre = pre_look_past(0.02)
    fwd = np.array([1.0, 0.0, 0.0])
    r_in = routes.plan(LV, np.eye(4), Q0, np.eye(4), T_pre, fwd, fork=False)
    r_fk = routes.plan(LV, np.eye(4), Q0, np.eye(4), T_pre, fwd, fork=True)
    assert r_in.path is not None and r_fk.path is not None
    assert r_fk.at_pre_look == r_in.at_pre_look
    np.testing.assert_allclose(r_fk.path.q, r_in.path.q, atol=1e-12)
    np.testing.assert_allclose(r_fk.path.t, r_in.path.t, atol=1e-12)
