"""Step 3b, the choice at the staging pose (press_button.choose_button): the chosen dome's panel frame from the same
measurement, the collision boxes moved with it, the target kept when there is no UI, and no choice in time an Abort
(back to the start). A stand-in Run, no ROS motion. Mock tests: nothing here ran on the robot."""

import argparse

import numpy as np
import pytest

pb = pytest.importorskip("button_press.press_button")  # needs rclpy, cv_bridge + rammp interfaces

from button_press import Abort  # noqa: E402
from button_press.dome_choice import Domes  # noqa: E402
from button_press.dome_pattern import LAYOUT, NAMES  # noqa: E402

N_BASE = np.array([-1.0, 0.0, 0.0])  # the panel faces the arm (-x in base)
PITCH_M = 0.0193


def run_with(chooser):
    run = pb.Run.__new__(pb.Run)
    run.args = argparse.Namespace(target="start_30s", execute=True)
    run.steps, run.obstacles, run.logged = [], [], []
    run.step = lambda name, fraction, pausable=True: run.steps.append(name)
    run.log = run.logged.append
    run.set_obstacles = lambda origin, R, label: run.obstacles.append((np.array(origin), label))
    run.chooser = chooser
    run.domes = Domes(
        px={n: (300.0 + 40 * LAYOUT[i][0], 180.0 + 40 * LAYOUT[i][1]) for i, n in enumerate(NAMES)}, s_px=40.0
    )
    # each dome's centre in base: on the panel plane x = 0.8, y left, z up (the layout's y is down the panel)
    run.domes_base = {
        n: np.array([0.8, -PITCH_M * LAYOUT[i][0], 0.3 - PITCH_M * LAYOUT[i][1]]) for i, n in enumerate(NAMES)
    }
    run.domes_normal, run.domes_frame = N_BASE, "frame"
    return run


def args():
    return pb.Args(target="start_30s", choose_on_screen=True)


def test_the_chosen_dome_becomes_the_target_and_its_frame_comes_from_the_same_measurement():
    seen = []

    def chooser(run, domes, frame):
        seen.append((domes, frame))
        return "wgt_time_defrost"

    run = run_with(chooser)
    origin0, R0 = pb.panel_frame(run.domes_base["start_30s"], N_BASE)
    a, origin, R = pb.choose_button(run, args(), origin0, R0)
    assert a.target == "wgt_time_defrost" and run.args.target == "wgt_time_defrost"
    assert np.allclose(origin, run.domes_base["wgt_time_defrost"])
    assert np.allclose(R, R0)  # one panel plane: only the origin moves
    assert run.steps == ["choose"] and seen == [(run.domes, "frame")]
    ((box_origin, label),) = run.obstacles
    assert np.allclose(box_origin, origin) and label == "chosen wgt_time_defrost"
    assert run.logged[-1]["chosen"] == "wgt_time_defrost"
    # Defrost (top middle) is up-left of Start (bottom right): panel x right is -y in base here, so +y and up
    d = origin - origin0
    assert d[1] > 0 and d[2] > 0 and np.linalg.norm(d) == pytest.approx(PITCH_M * np.hypot(0.52, 0.97), rel=1e-6)


def test_choosing_the_staging_target_changes_nothing():
    run = run_with(lambda *_: "start_30s")
    origin0, R0 = pb.panel_frame(run.domes_base["start_30s"], N_BASE)
    a, origin, R = pb.choose_button(run, args(), origin0, R0)
    assert a.target == "start_30s" and run.obstacles == [] and origin is origin0


def test_no_ui_to_choose_on_presses_the_target():
    run = run_with(lambda *_: None)
    origin0, R0 = pb.panel_frame(run.domes_base["start_30s"], N_BASE)
    a, origin, R = pb.choose_button(run, args(), origin0, R0)
    assert a.target == "start_30s" and origin is origin0 and run.logged[-1]["how"] == "no UI"


def test_no_choice_in_time_is_an_abort_so_the_run_goes_back_to_the_start():
    def chooser(*_):
        raise TimeoutError("no button chosen in 10 min")

    run = run_with(chooser)
    with pytest.raises(Abort, match="nothing was pressed"):
        pb.choose_button(run, args(), *pb.panel_frame(run.domes_base["start_30s"], N_BASE))


def test_a_cancel_while_choosing_is_not_caught_the_arm_holds():
    class Cancelled(Exception):
        pass

    def chooser(*_):
        raise Cancelled()

    run = run_with(chooser)
    with pytest.raises(Cancelled):
        pb.choose_button(run, args(), *pb.panel_frame(run.domes_base["start_30s"], N_BASE))


def test_without_a_measurement_there_is_nothing_to_choose():
    run = run_with(lambda *_: pytest.fail("asked without domes"))
    run.domes = None
    origin0, R0 = pb.panel_frame(np.zeros(3) + [0.8, 0, 0.3], N_BASE)
    a, origin, _ = pb.choose_button(run, args(), origin0, R0)
    assert a.target == "start_30s" and origin is origin0
