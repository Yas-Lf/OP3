from types import MethodType

import numpy as np
import pytest

pytest.importorskip("sb3_contrib")
from hedge_replay import band_order, hedge_orders, Shadow
from op3_env import OP3Env, split_of


@pytest.mark.parametrize("sign", [1, -1])
def test_band_boundaries_and_capacity(sign):
    assert band_order(sign*7000, 0, 5000) == 0
    assert band_order(sign*7000.01, 0, 7000) == -sign
    assert band_order(sign*9000, 0, 5000) == -sign*4000
    assert band_order(sign*9000, -sign*49999, 7000) == -sign


@pytest.mark.parametrize("target", [5000,7000])
def test_fixed_book_matches_independent_replay(target):
    a, b = OP3Env(), OP3Env()
    run = next(r for r in a.run_ids if split_of(r) == "validation" and not a._runs[r].usable[2:].all())
    state = a.reset(run)
    b.reset(run)
    b.band_target = target
    b._hedge_orders = MethodType(hedge_orders, b)
    shadow = Shadow(target)
    rng = np.random.default_rng(42)
    total = fees = fines = 0.
    while True:
        quote = state["rtm"]
        mask = a.action_masks()
        np.testing.assert_array_equal(mask, b.action_masks())
        action = a.actions[rng.choice(np.flatnonzero(mask))]
        state, _, done, info = a.step(action)
        _, reward, _, actual = b.step(action)
        total += reward
        fines += actual["delta_fine"]
        fees += sum(x["fee"]+x["spread_cost"] for x in actual["hedge_orders"])
        end = info["settlement"]["price"] if done else state["rtm"]["mid"]
        shadow.update(info, quote, end, info["portfolio_delta"]-info["rtm_position"],
                      state["account"]["nlv"], 0)
        assert shadow.position == actual["rtm_position"]
        assert shadow.pnl == pytest.approx(total, abs=1e-6)
        assert shadow.rtm_cost == pytest.approx(fees)
        assert shadow.fines == pytest.approx(fines)
        if done:
            break
