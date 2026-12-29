import pytest

pytest.importorskip("sb3_contrib")
import torch
from sb3_contrib import MaskablePPO

from hold_experiment import Behavior, initialize, settings
from op3_v2_gym import ExperimentEnv


def test_initial_bias_only_changes_finish_logit():
    torch.set_num_threads(1)
    opts = settings("E2")
    model = MaskablePPO("MlpPolicy", ExperimentEnv(**opts), device="cpu", seed=42)
    original = {k:v.clone() for k,v in model.policy.state_dict().items()}
    stats = initialize(model, opts, .3)
    assert stats["states"] == 218 and stats["after"] == pytest.approx(.3,abs=1e-5)
    assert model.policy.action_net.bias.requires_grad
    original["action_net.bias"][0] = stats["bias"]
    for name, value in model.policy.state_dict().items():
        torch.testing.assert_close(value,original[name])


def test_finish_classification():
    env = ExperimentEnv(**settings("E3"))
    env.reset(seed=42)
    tracker = Behavior()
    for i in [0,1,0]:
        mask = env.action_masks()
        tracker.observe(env.step(i)[-1],mask[1:].any())
    assert tracker.counts["ticks"] == 2
    assert tracker.counts["voluntary"] == tracker.counts["holds"] == 1
    assert tracker.counts["full"] == 0
    assert tracker.counts["contracts"] == 5
    for _ in range(10):
        mask = env.action_masks()
        tracker.observe(env.step(1)[-1],mask[1:].any())
    assert tracker.counts["full"] == 1 and tracker.counts["active"] == 2


def test_sweep_changes_only_initial_probability():
    from hold_experiment import INITIAL, study
    archive, output, jobs = study(True)
    assert archive != study(False)[0] and output != study(False)[1]
    assert jobs == [(arm, seed) for seed in (42, 43) for arm in ("E5", "E6", "E7")]
    for arm, probability in zip(("E5", "E6", "E7"), (.05, .10, .15)):
        assert settings(arm) == settings("E4")
        assert INITIAL[arm] == probability


def test_sampling_preserves_mask_and_market_streams():
    import numpy as np
    from hold_sampling import Sampler
    torch.set_num_threads(1)
    env = ExperimentEnv(**settings("E5"))
    obs, _ = env.reset(seed=42)
    model = MaskablePPO("MlpPolicy", env, device="cpu", seed=42)
    masks = np.stack([env.action_masks()]*2)
    masks[0,1:] = False
    batch = np.stack([obs]*2)
    for temp in (.5, 1.):
        a = Sampler(temp, 0, ["a","b"])
        b = Sampler(temp, 0, ["b","a"])
        for _ in range(5):
            actions = a(model,batch,masks,["a","b"])
            assert actions[0] == 0
            assert actions[1] == b(model,batch[1:],masks[1:],["b"])[0]
