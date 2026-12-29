import numpy as np
import pytest

from op3_env import Trade
from op3_v2 import OP3V2, Close
from op3_finance import valuation, financial_features, fair_value_action
from test_op3_env import RUN, make_data


def test_multi_order_and_one_hedge(tmp_path):
    def puts(t, o):
        o.loc[o.option.str.endswith("P"), "delta"] = -.5
    e = OP3V2(data_dir=make_data(tmp_path, edit=puts))
    e.reset(RUN)
    assert len(e.actions) == 211
    state, first, _, info = e.step(Trade("RTM50C","buy",500))
    assert state["tick"] == 2 and state["orders_remaining"] == 5
    assert first == pytest.approx(-1000)
    assert len(info["option_fills"]) == 5 and info["hedge_orders"] == []
    before = e._account()
    with pytest.raises(ValueError):
        e.step(Trade("RTM50P","buy",750))
    assert e._account() == before
    state, second, _, info = e.step(Trade("RTM50P","buy",500))
    assert info["advanced"] and state["tick"] == 3
    assert second == pytest.approx(-1000) and not info["hedge_orders"]
    assert state["orders_remaining"] == 10
    assert e._nlv_log[2] == 0


def test_soft_band_and_hard_exchange_limits(tmp_path):
    def high_delta(t, o):
        o["delta"] = 1.
    path = make_data(tmp_path, edit=high_delta)
    e = OP3V2(data_dir=path)
    e.reset(RUN)
    order = Trade("RTM50C","buy",750)
    _, r, _, info = e.step(order)
    assert [a["size"] for a in info["option_fills"]] == [100]*7+[50]
    assert info["delta_fine"] == 0 and r == pytest.approx(-1500)
    _, r, _, info = e.step()
    assert info["portfolio_delta"] == 25000 and info["delta_fine"] == 1800
    assert r == pytest.approx(-2800) and len(info["hedge_orders"]) == 5
    assert not e.action_masks()[e.actions.index(Trade("RTM50C","buy",300))]
    strict = OP3V2(mask_delta=True, data_dir=path)
    strict.reset(RUN)
    assert not strict.action_masks()[strict.actions.index(order)]
    with pytest.raises(ValueError):
        strict.step(order)


def test_close_and_gross_limit(tmp_path):
    e = OP3V2(data_dir=make_data(tmp_path))
    e.reset(RUN)
    e.step(Trade("RTM50C","buy",1000))
    e.step(Trade("RTM51C","sell",1000))
    e.step(Trade("RTM52C","buy",500))
    with pytest.raises(ValueError):
        e.step(Trade("RTM48C","sell",5))
    e.step()  # The buy direction is locked for the rest of this tick.
    e.step(Trade("RTM52C","sell",5))
    e.step()
    info = e.step(Close("RTM52C"))[-1]
    assert info["option_positions"]["RTM52C"] == 0
    assert [o["size"] for o in info["option_fills"]] == [100]*4+[95]


def test_gaps_settlement_and_logs(tmp_path):
    e = OP3V2(data_dir=make_data(tmp_path, unusable=[3]))
    e.reset(RUN)
    rewards = [e.step(Trade("RTM50C","buy",10))[1]]
    while True:
        if e._tick in (3,299):
            assert np.flatnonzero(e.action_masks()).tolist() == [0]
        _, r, done, info = e.step()
        rewards.append(r)
        if done:
            break
    assert sum(rewards) == pytest.approx(info["settlement"]["nlv"])
    assert len(e.evaluation_log()) == 298
    assert e.evaluation_log().pnl_to_settlement.iloc[0] == pytest.approx(sum(rewards))
    assert e.evaluation_log().pnl_3_ticks.iloc[0] == pytest.approx(sum(rewards[:4]))


def test_valuation_uses_only_visible_forecast(tmp_path):
    e = OP3V2(data_dir=make_data(tmp_path))
    state = e.reset(RUN)
    sigma, fair, buy, sell = valuation(state)
    assert sigma == pytest.approx(.25)
    np.testing.assert_allclose(fair[::2]-fair[1::2], [2,1,0,-1,-2], atol=1e-12)
    np.testing.assert_allclose(buy+sell, -4)
    state.update(next_week_vol_low=.28, next_week_vol_high=.32)
    assert valuation(state)[0] == pytest.approx(np.sqrt((223*.25**2+75*.30**2)/298))
    assert np.isfinite(financial_features(state)).all()
    assert e.action_masks()[fair_value_action(e,state)]


def test_gae_decays_on_market_clock_only():
    torch = pytest.importorskip("torch")
    pytest.importorskip("sb3_contrib")
    from op3_v2_gym import ExperimentEnv, MarketTimeBuffer
    e = ExperimentEnv()
    b = MarketTimeBuffer(5,e.observation_space,e.action_space,device="cpu",gamma=1.,gae_lambda=.5)
    b.observations[:,0,0] = [2,2,3,3,2]
    b.rewards[:,0] = [0,0,0,10,20]
    b.episode_starts[:,0] = [1,0,0,0,1]
    b.compute_returns_and_advantage(torch.tensor([3.]),np.array([False]))
    np.testing.assert_allclose(b.returns[:,0], [5,5,10,10,23])


@pytest.mark.parametrize("execution,finance,width", [(False,False,104),(True,False,105),
                                                      (False,True,151),(True,True,152)])
def test_arms(execution,finance,width):
    pytest.importorskip("sb3_contrib")
    from op3_v2_gym import ExperimentEnv
    env = ExperimentEnv(execution=execution,finance=finance)
    x,_ = env.reset(seed=2)
    assert x.shape == (width,) and env.observation_space.contains(x)
    x,_,_,_,info = env.step(1)
    assert env.observation_space.contains(x)
    assert env.market_ticks == int(not execution)
    assert info["advanced"] == (not execution)


def test_finish_early_hedges_combined_book(tmp_path):
    e = OP3V2(data_dir=make_data(tmp_path))
    e.reset(RUN)
    state, _, _, info = e.step(Trade("RTM50C", "buy", 200))
    assert state["tick"] == 2 and not info["advanced"]
    assert state["account"]["rtm_position"] == 0
    state, _, _, info = e.step(Trade("RTM51C", "sell", 50))
    assert state["tick"] == 2 and state["orders_remaining"] == 7
    state, _, _, info = e.step()
    assert state["tick"] == 3 and info["advanced"]
    assert info["rtm_position"] == -7500 and len(info["hedge_orders"]) == 1
    assert state["orders_remaining"] == 10


@pytest.mark.parametrize("side,other", [("buy","sell"), ("sell","buy")])
def test_direction_lock(tmp_path,side,other):
    e = OP3V2(data_dir=make_data(tmp_path))
    e.reset(RUN)
    e.step(Trade("RTM50C",side,25))
    e.step(Trade("RTM50C",side,10))
    for a in (Close("RTM50C"), Trade("RTM50C",other,5)):
        assert not e.action_masks()[e.actions.index(a)]
        with pytest.raises(ValueError):
            e.step(a)
    e.step(Trade("RTM50P",other,10))
    e.step()
    e.step(Close("RTM50C"))
    assert not e.action_masks()[e.actions.index(Trade("RTM50C",side,5))]
    e.step(Trade("RTM50C",other,5))
    e.reset(RUN)
    assert e.action_masks()[e.actions.index(Trade("RTM50C",side,5))]


def test_buffered_hedge(tmp_path):
    e = OP3V2(data_dir=make_data(tmp_path),band_target=5000)
    e.reset(RUN)
    e.step(Trade("RTM50C","buy",100))
    assert not e.step()[3]["hedge_orders"]
    e.step(Trade("RTM50C","buy",50))
    info = e.step()[3]
    assert info["rtm_position"] == -2500 and info["portfolio_delta"] == 5000
