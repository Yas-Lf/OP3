"""Run: python -m pytest tests   (needs pytest)"""
import copy
import math
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from op3_baseline import baseline, play
from op3_env import OPTIONS, V1_SETTINGS, OP3Env, Trade, load_data, split_of

RUN = "00000000" + "0" * 24


def make_data(folder, unusable=(), quality="complete", edit=None):
    """A flat market: RTM 49.99/50.01, options 0.99/1.01, delta 0.5, vega 0.04, implied 20%, announced 25%.

    edit(ticks, options) can change the tables before they are saved.
    """
    ticks = pd.DataFrame({"run_id": RUN, "tick": range(300)})
    ticks["usable"] = (ticks.tick >= 2) & ~ticks.tick.isin(unusable)
    ticks = ticks.assign(rtm_bid=49.99, rtm_ask=50.01, rtm_price=50.0, rtm_last=50.0, announced_vol=0.25,
                         next_week_vol_low=np.nan, next_week_vol_high=np.nan)
    options = ticks[["run_id", "tick"]].merge(pd.DataFrame({"option": OPTIONS}), how="cross")
    options = options.assign(bid=0.99, ask=1.01, mid=1.0, implied_vol=0.20, implied_vol_reliable=True)
    for g, x in dict(delta=0.5, gamma=0.1, vega=0.04, theta=-0.05).items():
        options[g], options[g + "_announced"] = x, x
    if edit:
        edit(ticks, options)
    prices = ["bid", "ask", "mid", "implied_vol"]       # prices the policy must never see
    options.loc[options.tick.isin(ticks.tick[~ticks.usable]), prices] = np.nan
    ticks.loc[~ticks.usable, ["rtm_bid", "rtm_ask", "rtm_price", "rtm_last"]] = np.nan
    ticks.to_parquet(folder / "ticks.parquet")
    options.to_parquet(folder / "options.parquet")
    pd.DataFrame({"run_id": [RUN], "first_seen_tick": [1], "kind": ["current_week"],
                  "vol_low": [0.25]}).to_parquet(folder / "news.parquet")
    pd.DataFrame({"run_id": [RUN], "quality": [quality]}).to_parquet(folder / "runs.parquet")
    return folder


def advance(env, tick):
    while env._tick < tick:
        env.step(None)


# ---- settings, split, data

@pytest.mark.parametrize("change", [
    {"fine_rate": -0.01}, {"fill_delay_ticks": 1}, {"hedge_rule": "none"}, {"last_option_trade_tick": 299},
    {"trade_sizes": [1, 200]}, {"trade_sizes": []}, {"delta_band": 0}, {"unknown": 1},
    {"reward_weights": {"a": 1, "b": 0, "c": 0}}, {"reward_weights": {"a": 0, "b": -1, "c": 0}},
    {"split_percent": {"train": 80, "validation": 10, "test": 10}},
])
def test_unsupported_setting_stops(tmp_path, change):
    with pytest.raises(ValueError):
        OP3Env({**V1_SETTINGS, **change}, make_data(tmp_path))


def test_split_rule():
    names = {0: "train", 69: "train", 70: "validation", 84: "validation", 85: "test", 99: "test"}
    for bucket, name in names.items():
        assert split_of(f"{bucket:08x}" + "f" * 24) == name


def test_incomplete_run_and_run_without_usable_tick_are_refused(tmp_path):
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    with pytest.raises(ValueError):
        OP3Env(data_dir=make_data(tmp_path / "a", quality="incomplete")).reset(RUN)
    with pytest.raises(ValueError):
        OP3Env(data_dir=make_data(tmp_path / "b", unusable=range(300))).reset(RUN)


def test_vol_visible_before_its_news_stops(tmp_path):
    def early(ticks, options):
        ticks.loc[ticks.tick == 5, "announced_vol"] = 0.30      # no news ever said 30%
    with pytest.raises(ValueError):
        OP3Env(data_dir=make_data(tmp_path, edit=early))


# ---- one tick by hand

def test_trade_hedge_costs_and_reward_by_hand(tmp_path):
    def move(ticks, options):
        ticks.loc[ticks.tick >= 3, ["rtm_bid", "rtm_ask", "rtm_price", "rtm_last"]] = [50.09, 50.11, 50.10, 50.10]
        options.loc[options.tick >= 3, ["bid", "ask", "mid"]] = [1.07, 1.09, 1.08]
    env = OP3Env(data_dir=make_data(tmp_path, edit=move))
    state = env.reset(RUN)
    assert state["tick"] == 2 and state["ticks_remaining"] == 297 and state["account"]["nlv"] == 0
    assert state["options"]["RTM50C"]["implied_minus_announced"] == pytest.approx(-0.05)

    state, reward, done, info = env.step(Trade("RTM50C", "buy", 10))
    # buy 10 x 100 at 1.01, fee 10; delta +500, so sell 500 RTM at 49.99, fee 5
    cash = -1010 - 10 + 500 * 49.99 - 5
    assert info["status"] == "accepted" and not done
    assert info["cash"] == pytest.approx(cash) and info["rtm_position"] == -500
    assert info["fees"] == pytest.approx(15) and info["spread_costs"] == pytest.approx(10 + 5)
    assert info["nlv"] == pytest.approx(-30) and info["portfolio_delta"] == 0
    assert info["portfolio_vega"] == pytest.approx(0.04 * 100 * 10)
    # next tick: option +0.08 on 1,000, RTM +0.10 on -500
    parts = info["reward_parts"]
    assert reward == parts["hedged_pnl"] == pytest.approx(-30 + 80 - 50)
    assert parts["edge"] == pytest.approx(40 * 5)               # 40 dollars per point, 5 points
    assert parts["costs"] == pytest.approx(30) and parts["risk_penalty"] == 0
    assert info["limit_usage"] == pytest.approx(0.01)           # 500 / 50,000 and 10 / 1,000
    assert state["tick"] == 3 and state["account"]["nlv"] == pytest.approx(0)


def test_risk_weights_change_only_the_reward(tmp_path):
    env = OP3Env({**V1_SETTINGS, "reward_weights": {"a": 0, "b": 0, "c": 1000}}, make_data(tmp_path))
    env.reset(RUN)
    _, reward, _, info = env.step(Trade("RTM50C", "buy", 10))
    assert info["reward_parts"]["risk_penalty"] == pytest.approx(10)
    assert reward == pytest.approx(info["reward_parts"]["hedged_pnl"] - 10)


def test_unreliable_implied_vol_uses_announced_greeks_and_adds_no_edge(tmp_path):
    def blank(ticks, options):
        x = options.option == "RTM50C"
        options.loc[x, ["implied_vol", "delta", "gamma", "vega", "theta"]] = np.nan
        options.loc[x, "implied_vol_reliable"] = False
        options.loc[x, "delta_announced"] = 0.8
        options.loc[x, "vega_announced"] = 0.02
    env = OP3Env(data_dir=make_data(tmp_path, edit=blank))
    o = env.reset(RUN)["options"]["RTM50C"]
    assert math.isnan(o["implied_vol"]) and math.isnan(o["delta"]) and math.isnan(o["implied_minus_announced"])
    assert o["delta_announced"] == 0.8 and o["vega_announced"] == 0.02
    _, _, _, info = env.step(Trade("RTM50C", "buy", 10))
    assert info["rtm_position"] == -800 and info["portfolio_vega"] == pytest.approx(20)
    assert info["reward_parts"]["edge"] == 0


# ---- limits

def test_sizes_and_option_limits(tmp_path):
    env = OP3Env(data_dir=make_data(tmp_path, edit=lambda t, o: o.__setitem__("delta", 0.0)))
    env.reset(RUN)
    for size in (2, -10, 200, 10.5):
        info = env.step(Trade("RTM50C", "buy", size))[3]
        assert info["reject_reasons"] == ["size_not_allowed"] and info["option_fill"] is None
    assert env.step(Trade("RTM50C", "buy", 0))[3]["status"] == "accepted"
    with pytest.raises(ValueError):
        env.step(Trade("RTM53C", "buy", 1))

    for _ in range(10):
        assert env.step(Trade("RTM50C", "buy", 100))[3]["status"] == "accepted"
    assert env.step(Trade("RTM51C", "buy", 1))[3]["reject_reasons"] == ["option_net_limit"]
    for _ in range(15):
        info = env.step(Trade("RTM50P", "sell", 100))[3]
        assert info["status"] == "accepted"
    assert info["limit_usage"] == 1.0                           # gross 2,500, net -500
    info = env.step(Trade("RTM51C", "sell", 1))[3]
    assert info["reject_reasons"] == ["option_gross_limit"]
    assert info["option_positions"]["RTM51C"] == 0


def test_large_hedge_is_split_and_cut_to_fit_the_rtm_limit(tmp_path):
    env = OP3Env(data_dir=make_data(tmp_path, edit=lambda t, o: o.__setitem__("delta", 0.9)))
    env.reset(RUN)
    for _ in range(5):
        info = env.step(Trade("RTM50C", "buy", 100))[3]
    assert info["rtm_position"] == -45_000
    info = env.step(Trade("RTM50C", "buy", 100))[3]             # needs -54,000
    assert [x["size"] for x in info["hedge_orders"]] == [5_000]
    assert info["rtm_position"] == -50_000 and info["portfolio_delta"] == pytest.approx(4_000)
    assert info["status"] == "accepted" and not info["outside_delta_band"]
    # 4,000 + 9,000 would end outside the band
    info = env.step(Trade("RTM50C", "buy", 100))[3]
    assert info["reject_reasons"] == ["delta_band"] and info["option_positions"]["RTM50C"] == 600


def test_delta_drift_outside_the_band_allows_only_trades_that_reduce_it(tmp_path):
    def drift(ticks, options):
        options.loc[options.tick >= 20, "delta"] = 1.0
    env = OP3Env(data_dir=make_data(tmp_path, edit=drift))
    env.reset(RUN)
    for _ in range(6):
        env.step(Trade("RTM50C", "buy", 100))
    advance(env, 20)
    info = env.step(None)[3]                                    # delta 60,000, hedge stops at -50,000
    assert [x["size"] for x in info["hedge_orders"]] == [10_000, 10_000]
    assert info["outside_delta_band"] and info["portfolio_delta"] == 10_000 and info["status"] == "accepted"
    assert env.step(Trade("RTM51C", "buy", 1))[3]["reject_reasons"] == ["delta_band"]
    info = env.step(Trade("RTM50C", "sell", 10))[3]
    assert info["status"] == "accepted" and info["outside_delta_band"] and info["portfolio_delta"] == 9_000


# ---- unusable ticks and settlement

def test_unusable_tick_is_skipped_with_carried_marks(tmp_path):
    def move(ticks, options):
        options.loc[options.tick >= 4, ["bid", "ask", "mid"]] = [1.49, 1.51, 1.50]
        options.loc[options.tick >= 4, "delta"] = 0.6
    env = OP3Env(data_dir=make_data(tmp_path, unusable=[4, 5], edit=move))
    env.reset(RUN)
    env.step(Trade("RTM50C", "buy", 10))
    state, reward, _, _ = env.step(None)
    assert state["tick"] == 4 and not state["usable"] and reward == 0
    assert state["options"]["RTM50C"]["mid"] == 1.0             # carried from tick 3
    state, reward, _, info = env.step(Trade("RTM50C", "buy", 100))
    assert info["status"] == "skipped_unusable" and not info["usable"] and reward == 0
    assert info["option_positions"]["RTM50C"] == 10 and info["hedge_orders"] == []
    assert info["reward_parts"]["costs"] == 0
    state, reward, _, _ = env.step(None)                        # tick 5 -> 6, prices are back
    assert state["tick"] == 6 and state["usable"] and reward == pytest.approx(500)
    assert env.step(None)[3]["rtm_position"] == -600


@pytest.mark.parametrize("last_usable, price", [(True, 51.0), (False, 50.0)])
def test_last_tick_rejects_trades_and_settles(tmp_path, last_usable, price):
    def end(ticks, options):
        ticks.loc[ticks.tick == 299, "rtm_last"] = 51.0
    env = OP3Env(data_dir=make_data(tmp_path, unusable=[] if last_usable else [299], edit=end))
    env.reset(RUN)
    rewards = [env.step(Trade("RTM50C", "buy", 10))[1], env.step(Trade("RTM52P", "sell", 5))[1]]
    while env._tick < 298:
        rewards.append(env.step(None)[1])
    state, reward, done, info = env.step(Trade("RTM49C", "buy", 1))
    assert info["status"] == "accepted" and not done            # tick 298 is the last one allowed
    rewards.append(reward)
    nlv_start = state["account"]["nlv"]
    state, reward, done, info = env.step(Trade("RTM50C", "buy", 10))
    rewards.append(reward)
    assert done and info["option_fill"] is None
    assert info["status"] == ("rejected" if last_usable else "skipped_unusable")
    if last_usable:
        assert info["reject_reasons"] == ["too_late_for_option_trade"]
    settled = info["cash"] + 1000 * max(price - 50, 0) + 100 * (price - 49) - 500 * (52 - price) \
        + info["rtm_position"] * price
    assert info["settlement"] == {"price": price, "nlv": pytest.approx(settled)}
    assert reward == pytest.approx(settled - nlv_start) and sum(rewards) == pytest.approx(settled)
    assert state["account"]["nlv"] == state["account"]["cash"] == pytest.approx(settled)
    assert state["account"]["rtm_position"] == 0 and not any(state["account"]["option_positions"].values())
    with pytest.raises(RuntimeError):
        env.step(None)


# ---- real runs

@pytest.fixture(scope="module")
def env():
    return OP3Env()


def test_expanded_dataset_is_opt_in(env):
    expanded = OP3Env(data_dir=Path(__file__).resolve().parents[1] / "data" / "expanded")
    assert len(env.run_ids) == 322
    assert set(env.run_ids) < set(expanded.run_ids)
    assert len(expanded.run_ids) == 498
    for run in expanded._runs.values():
        assert np.isfinite(run.ticks["rtm_last"][run.usable][-1])


def test_no_look_ahead(env):
    """Scrambling everything after a tick must not change what the policy saw up to that tick."""
    run_id, cut = next(r for r in env.run_ids if split_of(r) == "test"), 120
    other = OP3Env()
    run = copy.deepcopy(env._runs[run_id])
    for table in (run.ticks, run.options):
        for name, a in table.items():
            if name != "implied_vol_reliable":
                a[cut + 1:] = a[cut + 1:] * 1.7 + 3
    other._runs = {run_id: run}
    a, b = env.reset(run_id), other.reset(run_id)
    while a["tick"] <= cut:
        assert repr(a) == repr(b)
        tick = a["tick"]
        (a, ra, _, ia), (b, rb, _, ib) = env.step(baseline(a)), other.step(baseline(b))
        if tick < cut:
            assert ra == rb and repr(ia) == repr(ib)
        else:       # the last reward runs to the start of tick cut + 1, everything else must match
            ia.pop("reward_parts"), ib.pop("reward_parts")
            assert repr(ia) == repr(ib)


@pytest.mark.parametrize("seed", range(4))
def test_random_policy_never_breaks_a_limit(env, seed):
    """Aggressive random trading on held-out runs, with a trade tried on every tick."""
    rng = random.Random(seed)
    favourite = rng.sample(OPTIONS, 3)      # few options, so that the limits are really reached

    def policy(state):
        return Trade(rng.choice(favourite), rng.choice(["buy", "buy", "sell"]), rng.choice([25, 50, 100]))
    run_id = [r for r in env.run_ids if split_of(r) == "test"][seed]
    summary, rows = play(env, run_id, policy)
    assert summary["reward_sum"] == pytest.approx(summary["final_pnl"], abs=1e-6)
    assert summary["max_rtm"] <= 50_000 and summary["max_option_net"] <= 1_000
    assert summary["max_option_gross"] <= 2_500 and summary["last_option_trade_tick"] <= 298
    assert rows[-1]["tick"] == 299 and "too_late_for_option_trade" in rows[-1]["reject_reasons"]


def test_evaluation_log(env):
    run_id = env.run_ids[0]
    env.reset(run_id)
    with pytest.raises(RuntimeError):
        env.evaluation_log()
    _, rows = play(env, run_id)
    log, rewards = env.evaluation_log(), [r["reward"] for r in rows]
    assert log.tick.tolist() == [r["tick"] for r in rows]
    np.testing.assert_allclose(log.pnl_to_settlement, np.cumsum(rewards[::-1])[::-1], atol=1e-6)
    for n in (3, 15, 30):
        x = log[f"pnl_{n}_ticks"]
        assert x.isna().sum() == n and x.isna().iloc[-n:].all()
        assert x.iloc[50] == pytest.approx(sum(rewards[50:50 + n]))


def test_baseline_picks_the_largest_vega_weighted_gap(env):
    state = env.reset(env.run_ids[0])
    for o in state["options"].values():
        o.update(implied_vol_reliable=False, implied_vol=math.nan, vega=math.nan)
    assert baseline(state) is None
    state["announced_vol"] = 0.20
    state["options"]["RTM48C"].update(implied_vol_reliable=True, implied_vol=0.30, vega=0.01)
    state["options"]["RTM50P"].update(implied_vol_reliable=True, implied_vol=0.25, vega=0.05)
    assert baseline(state) == ("RTM50P", "sell", 10)
    state["options"]["RTM52C"].update(implied_vol_reliable=True, implied_vol=0.10, vega=0.05)
    assert baseline(state) == ("RTM52C", "buy", 10)
    for o in state["options"].values():
        o["implied_vol"] = 0.20
    assert baseline(state) is None


@pytest.mark.parametrize("rate", [0, 0.1, 0.25])
def test_delta_fine_once_per_tick_including_gap_and_settlement(tmp_path, rate):
    def drift(ticks, options):
        options.loc[options.tick >= 297, "delta"] = 1.0
    env = OP3Env({**V1_SETTINGS, "fine_rate": rate}, make_data(tmp_path, unusable=[298], edit=drift))
    env.reset(RUN)
    for _ in range(6):
        env.step(Trade("RTM50C", "buy", 100))
    advance(env, 297)
    start = env._nlv()
    for tick in range(297, 300):
        _, _, _, info = env.step()
        assert info["delta_fine"] == pytest.approx(3000 * rate)
    # 20k more hedge shares at two cents, then 600 ATM calls expire worthless.
    assert info["settlement"]["nlv"] == pytest.approx(start - 400 - 60000 - 9000 * rate)


def test_masks_match_execution_and_clock(tmp_path):
    def drift(ticks, options):
        options.loc[options.tick >= 20, "delta"] = 1.0
    env = OP3Env(data_dir=make_data(tmp_path, unusable=[21], edit=drift))
    env.reset(RUN)
    assert len(set(env.actions)) == 121 and env.actions[0] is None
    assert env.action_masks().all()
    for _ in range(6):
        env.step(Trade("RTM50C", "buy", 100))
    advance(env, 20)
    mask = env.action_masks()
    assert mask[env.actions.index(Trade("RTM50C", "sell", 10))]
    assert not mask[env.actions.index(Trade("RTM50C", "buy", 1))]
    for action, allowed in zip(env.actions, mask):
        branch = copy.deepcopy(env)
        assert allowed == (branch.step(action)[3]["status"] == "accepted")
    env.step()
    assert env.action_masks().nonzero()[0].tolist() == [0]
    advance(env, 298)
    assert env.action_masks().sum() > 1
    env.step()
    assert env.action_masks().nonzero()[0].tolist() == [0]
    env.step()
    with pytest.raises(RuntimeError):
        env.action_masks()
