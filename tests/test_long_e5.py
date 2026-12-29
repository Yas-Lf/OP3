import pytest
pytest.importorskip("sb3_contrib")
import torch
import pandas as pd
from long_e5 import (MaskablePPO, make_env, Monitor, MarketTimeBuffer, PARAMS,
                     advance, snapshot, restore, evaluate, report, ROLLOUT)


def test_resume_and_split_evaluation(tmp_path):
    torch.set_num_threads(1)
    model = MaskablePPO("MlpPolicy",make_env(),seed=42,gae_lambda=.93,
                        rollout_buffer_class=MarketTimeBuffer,**PARAMS)
    log = Monitor()
    row = advance(model,log)
    assert row["decisions"] == ROLLOUT and row["gradient_steps"] == 80
    assert 0 < row["normalized_entropy"] <= 1
    assert any(t.used for t in log.track)
    path = tmp_path/"latest.pkl"
    snapshot(model,log,[row],path)
    expected = advance(model,log)
    other,tracker,rows = restore(path)
    assert rows == [row]
    assert advance(other,tracker) == expected
    for key,value in model.policy.state_dict().items():
        assert torch.equal(value,other.policy.state_dict()[key])
    folder = tmp_path/"E5-42"
    folder.mkdir()
    model.save(folder/"100000.zip")
    frames = []
    from op3_v2_gym import ExperimentEnv
    for split in ("train","validation"):
        ids = ExperimentEnv(split).ids[:1]
        for temp in (0.,.5,1.):
            frames.append(evaluate((tmp_path,42,100000,split,ids,temp,0)))
    report(pd.concat(frames),tmp_path,100000)
    gap = pd.read_csv(tmp_path/"100000_gap.csv")
    assert len(gap)==3 and gap.train_minus_validation.notna().all()


def test_mask_refresh_preserves_policy_and_gradients():
    from resume_e5 import FreshCategorical
    from sb3_contrib.common.maskable.distributions import MaskableCategorical
    torch.manual_seed(42)
    logits = torch.randn(16,211,requires_grad=True)
    mask = torch.rand_like(logits) > .3
    old = MaskableCategorical(logits=logits)
    new = FreshCategorical(logits=logits)
    for m in (mask, ~mask, None):
        old.apply_masking(m)
        new.apply_masking(m)
        assert torch.equal(old.probs,new.probs)
        assert torch.equal(old.entropy(),new.entropy())
        grads = [torch.autograd.grad(d.entropy().sum(),logits,retain_graph=True)[0]
                 for d in (old,new)]
        assert torch.equal(*grads)
    new.probs = torch.zeros_like(new.probs)
    new.apply_masking(mask)
    assert (new.probs[~mask]==0).all()
    torch.testing.assert_close(new.probs.sum(-1),torch.ones(16))
