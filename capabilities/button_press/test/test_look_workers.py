"""The looks' worker processes (Run.start_pool / submit / wait_result) and the scene look started before preflight
(Run.start_scene_look / scene_search / close). No ROS: Runs built without __init__, the search itself faked."""

import math
import threading
import time

import pytest

pb = pytest.importorskip("button_press.press_button")  # needs rclpy + rammp interfaces
from button_press import Abort  # noqa: E402


def bare_run(checkpoint=lambda: None):
    run = pb.Run.__new__(pb.Run)
    run.checkpoint, run.pool, run._look, run._look_stop = checkpoint, None, None, threading.Event()
    run.clear, run.bag, run._console, run._log_f = None, None, None, None
    run.per = type("Per", (), {"stop_scene": lambda self: None})()
    run.world = type("World", (), {"clear": lambda self: None})()
    return run


def boom():
    raise ValueError("bad frame")


def test_a_job_runs_in_a_forked_worker_and_the_pool_ends_with_the_run(monkeypatch):
    monkeypatch.setattr(pb, "LOOK_WORKERS", 5)
    run = bare_run()
    run.start_pool()
    assert run.pool is not None
    assert pb.wait_result(run.submit(math.hypot, 3.0, 4.0), run.checkpoint, "test") == 5.0
    with pytest.raises(ValueError, match="bad frame"):  # the worker's own exception, raised here
        pb.wait_result(run.submit(boom), run.checkpoint, "test")
    pool = run.pool
    run.close()
    assert run.pool is None
    with pytest.raises(ValueError, match="not running"):  # its workers are gone
        pool.apply_async(math.hypot, (3.0, 4.0))


def test_without_workers_the_job_runs_in_the_node(monkeypatch):
    monkeypatch.setattr(pb, "LOOK_WORKERS", 0)
    run = bare_run()
    run.start_pool()
    assert run.pool is None
    assert pb.wait_result(run.submit(math.hypot, 3.0, 4.0), run.checkpoint, "test") == 5.0
    with pytest.raises(ValueError, match="bad frame"):
        pb.wait_result(run.submit(boom), run.checkpoint, "test")


class Silent:
    """A pool result that never arrives."""

    def get(self, timeout=None):
        time.sleep(timeout)
        import multiprocessing

        raise multiprocessing.TimeoutError


def test_a_worker_that_stops_answering_is_an_abort(monkeypatch):
    monkeypatch.setattr(pb, "LOOK_RESULT_TIMEOUT_S", 0.3)
    with pytest.raises(Abort, match="stopped answering"):
        pb.wait_result(Silent(), lambda: None, "the scene camera's search")


def test_a_cancel_while_waiting_for_a_worker_is_raised():
    def cancelled():
        raise RuntimeError("Cancelled")

    with pytest.raises(RuntimeError, match="Cancelled"):
        pb.wait_result(Silent(), cancelled, "the panel plane fit")


def test_the_scene_look_started_before_preflight_is_the_one_taken(monkeypatch):
    calls = []

    def search(run, target, use_detections, stopped):
        calls.append((target, use_detections, stopped is not None))
        time.sleep(0.2)
        return {"fits": ["fit"]}

    monkeypatch.setattr(pb, "search_scene", search)
    run = bare_run()
    run.start_scene_look("start_30s", True)
    assert run.scene_search("start_30s", True) == {"fits": ["fit"]}
    assert calls == [("start_30s", True, True)]  # one search, on its own thread (a stop callable, not checkpoint)
    run.scene_search("start_30s", True)  # taken once: a second look searches again, in the run's thread
    assert calls[-1] == ("start_30s", True, False)


def test_a_cancel_while_waiting_for_the_scene_look_is_raised_and_close_ends_the_look(monkeypatch):
    def search(run, target, use_detections, stopped):
        while not stopped():
            time.sleep(0.01)
        raise Abort("the run ended before the scene look did")

    def cancelled():
        raise RuntimeError("Cancelled")

    monkeypatch.setattr(pb, "search_scene", search)
    run = bare_run(cancelled)
    run.start_scene_look("start_30s", True)
    look = run._look
    with pytest.raises(RuntimeError, match="Cancelled"):
        run.scene_search("start_30s", True)
    assert not look.done()  # still searching: the run's end stops it
    run._look = look
    t0 = time.monotonic()
    run.close()
    assert look.done() and time.monotonic() - t0 < 1.0


def test_a_run_that_ends_before_its_first_look_stops_the_search(monkeypatch):
    """Preflight failed: the search started beside it is stopped and waited for before the run's files close."""
    stopped_seen = []

    def search(run, target, use_detections, stopped):
        while not stopped():
            time.sleep(0.01)
        stopped_seen.append(True)
        raise Abort("the run ended before the scene look did")

    monkeypatch.setattr(pb, "search_scene", search)
    run = bare_run()
    run.start_scene_look("start_30s", True)
    run.close()
    assert stopped_seen == [True] and run._look is None


def test_the_scene_search_stops_when_told():
    run = bare_run()
    run.arm = type("Arm", (), {"ee_pos": lambda self: (0.0, 0.0, 0.0)})()
    with pytest.raises(Abort, match="ended before the scene look"):
        pb.search_scene(run, "start_30s", True, stopped=lambda: True)
