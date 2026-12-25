import numpy as np
import pytest

pytest.importorskip("gymnasium")
from op3_gym import TradingEnv, DOLLARS
from op3_env import OPTIONS, split_of


def test_split_seed_and_reward():
    env = TradingEnv()
    obs, info = env.reset(seed=7)
    assert env.reset(seed=7)[1] == info
    assert env.observation_space.contains(obs)
    assert all(split_of(r) == "train" for r in env.ids)
    with pytest.raises(ValueError):
        env.reset(options={"run_id": TradingEnv("validation").ids[0]})
    rng = np.random.default_rng(42)
    total = 0
    while True:
        mask = env.action_masks()
        action = int(rng.choice(np.flatnonzero(mask)))
        obs, reward, done, truncated, info = env.step(action)
        assert env.observation_space.contains(obs) and np.isfinite(obs).all()
        assert not truncated and info["status"] != "rejected"
        total += reward * DOLLARS
        if done:
            assert total == pytest.approx(info["settlement"]["nlv"])
            break


def test_mask_matches_hedge_orders():
    env = TradingEnv()
    env.reset(seed=2)
    sim = env.sim
    for tick in range(80):
        mask = env.action_masks()
        if tick % 5 == 0 and sim._run.usable[sim._tick]:
            def residual(pos):
                return abs(sim._delta(pos, sim._rtm + sum(sim._hedge_orders(pos))))
            base = residual(sim._pos)
            for i, trade in enumerate(sim.actions[1:], 1):
                pos = sim._pos.copy()
                pos[OPTIONS.index(trade.option)] += trade.size if trade.side == "buy" else -trade.size
                after = residual(pos)
                assert mask[i] == (abs(pos.sum()) <= 1000 and abs(pos).sum() <= 2500
                                   and (after <= 7000 or after < base))
        env.step(int(np.flatnonzero(mask)[-1]))
