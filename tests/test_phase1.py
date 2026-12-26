import pytest

pytest.importorskip("sb3_contrib")
import torch
from phase1 import (DummyVecEnv, TradingEnv, MaskablePPO, PARAMS, ROLLOUT,
                    TARGETS, LAMBDAS, SEEDS, save, restore, manifest)


def test_grid_and_splits():
    m = manifest()
    assert len(TARGETS)*len(LAMBDAS)*len(SEEDS) == 125
    assert max(TARGETS) == 999424
    assert all(t % ROLLOUT == 0 for t in TARGETS)
    assert set(m["train_sample"]) <= set(m["splits"]["train"])
    assert len(m["train_sample"]) == len(m["splits"]["validation"])
    assert set(m["train_sample"]).isdisjoint(m["splits"]["validation"] + m["splits"]["test"])


def test_resume_matches_continuous_training(tmp_path):
    torch.set_num_threads(1)
    env = DummyVecEnv([TradingEnv]*8)
    model = MaskablePPO("MlpPolicy", env, seed=42, gae_lambda=.95, **PARAMS)
    model.learn(ROLLOUT)
    save(model, env, tmp_path)
    model.learn(ROLLOUT, reset_num_timesteps=False)
    resumed = restore(tmp_path, DummyVecEnv([TradingEnv]*8))
    resumed.learn(ROLLOUT, reset_num_timesteps=False)
    assert resumed.num_timesteps == model.num_timesteps
    for a, b in zip(model.policy.parameters(), resumed.policy.parameters()):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
