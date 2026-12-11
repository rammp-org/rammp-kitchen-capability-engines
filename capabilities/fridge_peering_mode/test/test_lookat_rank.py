"""The look-at's goals ranked lazily (arm_views._lookat_attempts): the least-shifted candidate's
goals first; the other candidates are ranked only when none of those past the forearm's floor
plans, and then in the same order as ranking them all at once."""

import types

import numpy as np
import test_lookat  # noqa: F401 -- stubs rammp_arm and capability_engine when not installed
from fridge_peering_mode import arm_views as av
from fridge_peering_mode import level as lvl


def views(log):
    return types.SimpleNamespace(
        home_joints=np.zeros(7),
        lookat_seed=None,
        _ctx=types.SimpleNamespace(checkpoint=lambda: None),
        _arm=None,
        _log=types.SimpleNamespace(info=log.append),
        lookat_ranked=[],
    )


def candidates(n=5):
    return [(k, np.array([0.1 * k, 0.0, 0.0]), np.eye(4)) for k in range(n)]


def fake_rank(calls, roomy_at):
    def rank_goals(arm, lv, T, start, seeds, shift):
        k = int(round(shift / 0.1))
        calls.append(k)
        roomy = k in roomy_at
        return [lvl.Goal(f"c{k}", np.full(7, k), 1.0, 0.1 * k, shift, roomy)], []

    return rank_goals


def test_the_least_shifted_goal_past_the_forearm_is_tried_before_the_rest_are_ranked(
    monkeypatch,
):
    calls, log = [], []
    monkeypatch.setattr(lvl, "rank_goals", fake_rank(calls, roomy_at={0, 2, 3}))
    v = views(log)
    tries = av._ArmMoves._lookat_attempts(v, None, candidates(), np.zeros(7))
    k, _, _, goals, curobo = next(tries)
    assert (k, goals[0].name, curobo) == (0, "c0", False)
    assert calls == [0]  # nothing else ranked yet
    assert [g.name for g, *_ in v.lookat_ranked] == ["c0"]


def test_when_it_fails_the_rest_follow_in_the_full_ranking_order(monkeypatch):
    calls, log = [], []
    monkeypatch.setattr(lvl, "rank_goals", fake_rank(calls, roomy_at={0, 2, 3}))
    v = views(log)
    got = list(av._ArmMoves._lookat_attempts(v, None, candidates(), np.zeros(7)))
    names = [t[3][0].name if t[3] else f"curobo {t[0]}" for t in got]
    everything = sorted(
        [lvl.Goal(f"c{k}", np.full(7, k), 1.0, 0.1 * k, 0.1 * k, k in {0, 2, 3}) for k in range(5)],
        key=lvl.Goal.key,
    )
    assert names[:5] == [g.name for g in everything]
    assert names[5:] == [f"curobo {k}" for k in range(5)]
    assert sorted(calls) == [0, 1, 2, 3, 4]
    assert len(v.lookat_ranked) == 5


def test_no_goal_past_the_forearm_at_the_least_shift_ranks_all_first(monkeypatch):
    calls, log = [], []
    monkeypatch.setattr(lvl, "rank_goals", fake_rank(calls, roomy_at={3}))
    v = views(log)
    k, _, _, goals, _ = next(av._ArmMoves._lookat_attempts(v, None, candidates(), np.zeros(7)))
    assert goals[0].name == "c3" and sorted(calls) == [0, 1, 2, 3, 4]
