"""forked.in_order: jobs in forked workers, results taken in order (no ROS, no model).

python3 -m pytest -q capabilities/place_container/test/test_forked.py
"""

import os
import time

import pytest

from place_container import forked


class Refused(Exception):
    pass


class Stop(Exception):
    pass


def collect(fn, n, workers, checkpoint=lambda: None, **kw):
    with forked.in_order(fn, n, workers, checkpoint, Refused, **kw) as results:
        return [(ok, str(v) if not ok else v) for ok, v in results]


def job(i):
    if i % 3 == 1:
        raise Refused(f"job {i} refused")
    return i * i


@pytest.mark.parametrize("workers", [0, 1, 3, 8])
def test_results_come_back_in_the_jobs_order(workers):
    want = [(False, f"job {i} refused") if i % 3 == 1 else (True, i * i) for i in range(7)]
    assert collect(job, 7, workers) == want


def test_workers_are_other_processes():
    parent = os.getpid()
    pids = [v for ok, v in collect(lambda i: os.getpid(), 4, 2) if ok]
    assert len(pids) == 4 and parent not in pids


def test_in_process_each_job_runs_only_when_the_one_before_is_taken():
    ran = []

    def fn(i):
        ran.append(i)
        return i

    with forked.in_order(fn, 5, 0, lambda: None, Refused) as results:
        for _, v in results:
            if v == 1:
                break
    assert ran == [0, 1]


def test_in_process_other_exceptions_are_raised():
    def fn(i):
        raise KeyError("a bug")

    with pytest.raises(KeyError), forked.in_order(fn, 2, 0, lambda: None, Refused) as results:
        list(results)


def test_a_worker_exception_comes_back_as_its_result():
    def fn(i):
        if i == 1:
            raise KeyError("a bug")
        return i

    got = collect(fn, 3, 2)
    assert got[0] == (True, 0) and got[2] == (True, 2)
    assert got[1][0] is False and "a bug" in got[1][1]


def test_a_cancel_while_waiting_ends_the_search():
    calls = {"n": 0}

    def checkpoint():
        calls["n"] += 1
        if calls["n"] > 3:
            raise Stop

    t = time.monotonic()
    with pytest.raises(Stop):
        collect(lambda i: time.sleep(30), 2, 2, checkpoint)
    assert time.monotonic() - t < 5.0


def test_no_result_in_time_is_refused():
    with pytest.raises(Refused, match="stopped answering"):
        collect(lambda i: time.sleep(30), 1, 1, timeout_s=0.5)


def test_one_search_at_a_time():
    def fn(i):
        return i

    with forked.in_order(fn, 2, 2, lambda: None, Refused) as results:
        with pytest.raises(RuntimeError, match="already running"), forked.in_order(fn, 2, 2, lambda: None, Refused):
            pass
        assert [v for _, v in results] == [0, 1]
    assert collect(fn, 2, 2) == [(True, 0), (True, 1)]  # usable again once the first has ended
