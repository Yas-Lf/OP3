"""Regression checks for the Phase 4 diagnostics."""
import numpy as np
import pandas as pd
import pytest

from market_dynamics import changes
from switch_replay import Delay, continuing, positive_pair, rotation, protect, bot


def test_rotation_excludes_exits_and_pure_flips():
    q = np.array([200,-100,0])
    assert rotation(q, np.zeros(3))[0] == 0
    assert rotation(q, np.array([-300,-100,0]))[0] == 0
    size, removed, added = rotation(q, np.array([50,-40,200]))
    assert size == 150
    np.testing.assert_array_equal(removed, [150,-60,0])
    np.testing.assert_array_equal(added, [0,0,200])


def test_signal_is_causal_and_resets_at_news():
    gaps = {76:.12, 79:.08, 82:.01}
    assert continuing(gaps,79,.06,-100)
    gaps[82] = -.8
    assert continuing(gaps,79,.06,-100)
    assert not continuing(gaps,79,.06,100)
    assert not continuing({76:-.1,79:.08},79,.06,-100)
    assert not continuing({73:.1,76:.08},76,.06,-100)
    assert not continuing({79:.08},79,.06,-100)


def test_matching_uses_exact_ticks_and_keeps_future_out_of_history():
    g = pd.DataFrame([np.arange(75,dtype=float)])
    orig = changes(g,0).set_index("age").loc[4]
    g.loc[0,7] = 0
    changed = changes(g,0).set_index("age").loc[4]
    assert orig.recent == changed.recent and orig.future != changed.future
    g.loc[0,1] = np.nan
    assert np.isnan(changes(g,0).set_index("age").loc[4,"recent"])


@pytest.mark.parametrize("mode,expected", [
    ("baseline",[]), ("wait1",[79]), ("wait3",[79,80,81]),
    ("adaptive",[79,80]), ("rolling",[79,80,82,83])])
def test_release_and_reentry(mode,expected):
    rule = Delay(mode)
    assert [t for t in range(78,84) if rule.hold(t,t!=81)] == expected
    assert rule.hold(154,True) == (mode!="baseline")


def test_adaptive_cap_and_week_boundary():
    rule = Delay("adaptive")
    assert [t for t in range(89,96) if rule.hold(t,True)] == list(range(89,94))
    assert not rule.hold(150,True)


def test_positive_pair_requires_larger_same_side_edge_after_costs():
    old, new = np.array([-300,0,0]), np.array([0,-200,300])
    assert positive_pair(.1,old,new,np.array([-5,-9,12]),2)==(0,1)
    assert positive_pair(.1,old,new,np.array([-5,-3,12]),2) is None
    assert positive_pair(.1,old,new,np.array([-2,-9,12]),2) is None


def test_pin_restores_solver_and_leaves_other_instruments_free():
    solve = bot.linprog
    q = np.zeros(10)
    q[0] = 100
    snap = (50.,.02,np.ones(10),np.full(10,.01),np.ones(10),q,0)
    sec = {k:dict(ask=1.01,bid=.99) for k in bot.OPTS}
    batches,_ = protect(0,1,79,sec,snap,(.25,np.full(10,.25)))
    names = {k for batch in batches for k,_,_ in batch}
    assert bot.OPTS[0] not in names and names.intersection(bot.OPTS)
    assert solve is bot.linprog
