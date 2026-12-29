"""Compare E5 decision rules without updating the model."""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

from hold_experiment import ROOT, TARGETS, replay, study
from hold_report import check_counts, rates

LOCAL = study(True)[0]
OUT = ROOT/"results/hold_sampling"
REPEATS = 5


class Sampler:
    def __init__(self, temperature, repeat, ids):
        self.temperature = temperature
        # Pair random draws by market and decision index, independent of batch order.
        self.streams = {run: np.random.default_rng([20261228, repeat, i])
                        for i,run in enumerate(sorted(ids))}

    @torch.no_grad()
    def __call__(self, model, obs, masks, ids):
        tensor,_ = model.policy.obs_to_tensor(obs)
        logits = model.policy.get_distribution(tensor,action_masks=masks).distribution.logits
        probs = torch.softmax(logits.double()/self.temperature,dim=1).numpy()
        cdf = probs.cumsum(axis=1)
        draws = np.array([self.streams[i].random() for i in ids])
        actions = (cdf <= draws[:,None]*cdf[:,-1:]).sum(axis=1)
        assert masks[np.arange(len(ids)),actions].all()
        return actions


def run(job):
    seed,target,temp,repeat,ids = job
    sampler = Sampler(temp,repeat,ids) if temp else None
    scores = replay(("E5",seed,target,ids,LOCAL),sampler).sort_values("run_id").reset_index(drop=True)
    assert scores.run_id.tolist()==sorted(ids)
    check_counts(scores)
    if not temp:
        prior = pd.read_csv(LOCAL/f"E5-{seed}"/f"{target}.csv").sort_values("run_id").reset_index(drop=True)
        pd.testing.assert_frame_equal(scores,prior,atol=1e-5,rtol=0)
    print(seed,target,temp,repeat,round(scores.pnl.mean()),flush=True)
    return scores.assign(temperature=temp,repeat=repeat)


def summarize(data):
    keys = ["target","seed","temperature","repeat"]
    rows = []
    for values,g in data.groupby(keys):
        counts = g.sum(numeric_only=True)
        rows.append(dict(zip(keys,values),**rates(counts),pnl=g.pnl.mean(),
                         fines=g.fines.mean(),cost=(g.option_cost+g.rtm_cost).mean(),
                         orders_per_active=counts.orders/counts.active if counts.active else np.nan))
    runs = pd.DataFrame(rows)
    summary = runs.drop(columns=["seed","repeat"]).groupby(["target","temperature"]).mean()
    OUT.mkdir(exist_ok=True,parents=True)
    data.to_csv(OUT/"validation.csv",index=False,float_format="%.8f")
    runs.round(4).to_csv(OUT/"runs.csv",index=False)
    summary.round(4).to_csv(OUT/"comparison.csv")
    print(summary[["pnl","hold_pct","orders_per_tick","cost","fines"]].round(2).to_string())


if __name__=="__main__":
    cohort = json.loads((LOCAL/"cohort.json").read_text())
    frozen = json.loads((ROOT/"results/phase_1/manifest.json").read_text())
    assert cohort["splits"]==frozen["splits"] and cohort["dataset"]==frozen["dataset"]
    ids = cohort["splits"]["validation"]
    assert len(set(ids))==len(ids)==53
    jobs = [(s,t,temp,r,ids) for temp in (0.,.5,1.) for r in range(REPEATS if temp else 1)
            for t in reversed(TARGETS) for s in (42,43)]
    with ProcessPoolExecutor(4) as pool:
        summarize(pd.concat(pool.map(run,jobs),ignore_index=True))
