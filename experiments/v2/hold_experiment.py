"""E1–E7 training and paired validation on the original Phase 1 cohort."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json
from op3 import source
import shutil
import time

import numpy as np
import pandas as pd
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from op3_gym import DOLLARS
from op3_v2_gym import ExperimentEnv, MarketTimeBuffer
from phase1 import PARAMS, ROLLOUT, manifest, record

ROOT = Path(__file__).resolve().parents[2]
TARGETS = (25000, 50000, 100000)
INITIAL = dict(E1=None,E2=.30,E3=None,E4=.30,E5=.05,E6=.10,E7=.15)


def study(sweep):
    name = "hold_sweep" if sweep else "hold"
    arms = ("E5","E6","E7") if sweep else ("E1","E2","E3","E4")
    jobs = [(arm,seed) for seed in (42,43) for arm in arms]
    return ROOT/"models/v2"/name, ROOT/"results"/name, jobs


def settings(arm):
    return dict(execution=True,finance=True,option_budget=10,mask_delta=arm in ("E1","E2"),
                direction_lock=True,band_target=5000)


@torch.no_grad()
def initialize(model, options, target):
    """Fit one intercept to the masked initial distribution, leaving every weight trainable."""
    probe = ExperimentEnv(**options)
    obs, masks = [], []
    for run in probe.ids:
        x,_ = probe.reset(options={"run_id":run})
        m = probe.action_masks()
        if m[1:].any():
            obs.append(x)
            masks.append(m)
    policy = model.policy
    x = torch.as_tensor(np.stack(obs))
    def rate():
        dist = policy.get_distribution(x,action_masks=np.stack(masks)).distribution
        return dist.probs[:,0].mean().item()
    before = rate()
    if target is not None:
        lo,hi = -20.,20.
        for _ in range(24):
            mid = (lo+hi)/2
            policy.action_net.bias[0] = mid
            if rate()<target:
                lo = mid
            else:
                hi = mid
    return dict(before=before,after=rate(),bias=policy.action_net.bias[0].item(),states=len(obs))


class Behavior:
    def __init__(self):
        self.directions = {}
        self.used = 0
        self.counts = dict(ticks=0,holds=0,active=0,voluntary=0,forced=0,full=0,
                           orders=0,contracts=0,requests=0,decisions=0)

    def observe(self,info,can_trade):
        c = self.counts
        c["decisions"] += 1
        if info["status"]=="rejected":
            raise RuntimeError("Rejected action")
        fills = info["option_fills"]
        c["requests"] += int(bool(fills))
        for fill in fills:
            if self.directions.setdefault(fill["option"],fill["side"]) != fill["side"]:
                raise RuntimeError("Opposite fills on the same tick")
            c["orders"] += 1
            c["contracts"] += fill["size"]
            self.used += 1
        if info["advanced"]:
            if info["usable"] and info["tick"]<=298:
                c["ticks"] += 1
                if not self.used:
                    c["holds"] += 1
                else:
                    c["active"] += 1
                    if self.used == 10:
                        c["full"] += 1
                    elif can_trade:
                        c["voluntary"] += 1
                    else:
                        c["forced"] += 1
            self.directions.clear()
            self.used = 0


class TrainingLog(BaseCallback):
    def __init__(self):
        super().__init__()
        self.track = [Behavior() for _ in range(8)]

    def _on_step(self):
        for t,info,mask in zip(self.track,self.locals["infos"],self.locals["action_masks"]):
            t.observe(info,mask[1:].any())
        return True

    def interval(self):
        counts = {k:sum(t.counts[k] for t in self.track) for k in self.track[0].counts}
        for t in self.track:
            t.counts = Behavior().counts
        return counts


def train(job):
    torch.set_num_threads(1)
    arm,seed,local = job
    folder = local/f"{arm}-{seed}"
    folder.mkdir()
    opts = settings(arm)
    env = DummyVecEnv([lambda: ExperimentEnv(**opts)]*8)
    params = dict(PARAMS,seed=seed,gae_lambda=.93)
    model = MaskablePPO("MlpPolicy",env,rollout_buffer_class=MarketTimeBuffer,**params)
    initial = initialize(model,opts,INITIAL[arm])
    record(folder/"config.json",dict(initial=initial,settings=opts,params=params))
    print(folder.name,"initial",initial,flush=True)
    log = TrainingLog()
    ticks = 0
    start = time.monotonic()
    for target in TARGETS:
        while ticks<target:
            model.learn(ROLLOUT,reset_num_timesteps=False,callback=log)
            ticks = sum(e.market_ticks for e in env.envs)
            record(folder/"progress.json",dict(ticks=ticks,decisions=model.num_timesteps))
        model.save(folder/f"{target}.zip")
        record(folder/f"{target}.json",dict(arm=arm,seed=seed,target=target,market_ticks=ticks,
               seconds=time.monotonic()-start,total_decisions=model.num_timesteps,**log.interval()))
        print(folder.name,ticks,model.num_timesteps,flush=True)


def replay(task, sampler=None, *, split="validation"):
    torch.set_num_threads(1)
    arm,seed,target,ids,local = task
    folder = local/f"{arm}-{seed}"
    model = MaskablePPO.load(folder/f"{target}.zip",device="cpu")
    active,rows = [],[]
    for run in ids:
        env = ExperimentEnv(split,**settings(arm))
        obs,_ = env.reset(options={"run_id":run})
        active.append((env,obs,Behavior(),dict(arm=arm,seed=seed,target=target,run_id=run,
                      pnl=0.,fines=0.,rtm_cost=0.,option_cost=0.)))
    while active:
        masks = np.stack([e.action_masks() for e,*_ in active])
        observations = np.stack([a[1] for a in active])
        if sampler is None:
            actions,_ = model.predict(observations,deterministic=True,action_masks=masks)
        else:
            actions = sampler(model, observations, masks, [a[3]["run_id"] for a in active])
        remaining = []
        for (env,_,tracker,row),action,mask in zip(active,actions,masks):
            obs,r,done,_,info = env.step(int(action))
            tracker.observe(info,mask[1:].any())
            row["pnl"] += r*DOLLARS
            row["fines"] += info["delta_fine"]
            rtm = sum(x["spread_cost"]+x["fee"] for x in info["hedge_orders"])
            row["rtm_cost"] += rtm
            row["option_cost"] += info["reward_parts"]["costs"]-rtm
            if done:
                np.testing.assert_allclose(row["pnl"],info["settlement"]["nlv"],atol=1e-5,rtol=0)
                rows.append(dict(**row,**tracker.counts))
            else:
                remaining.append((env,obs,tracker,row))
        active = remaining
    return pd.DataFrame(rows)


def evaluate(task):
    arm,seed,target,_,local = task
    folder = local/f"{arm}-{seed}"
    scores = replay(task)
    scores.to_csv(folder/f"{target}.csv",index=False)
    print("validation",arm,seed,target,round(scores.pnl.mean()),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--evaluate-only",action="store_true")
    p.add_argument("--sweep",action="store_true",help="Run E5–E7 instead of E1–E4")
    args = p.parse_args()
    LOCAL, _, JOBS = study(args.sweep)
    m = manifest()
    frozen = json.loads((ROOT/"results/phase_1/manifest.json").read_text())
    assert all(m[k]==frozen[k] for k in ("dataset","splits"))
    ids = m["splits"]["validation"]
    if not args.evaluate_only:
        LOCAL.mkdir(parents=True)
        record(LOCAL/"cohort.json",dict(dataset=m["dataset"],splits=m["splits"]))
        for f in ("hold_experiment.py","op3_v2.py","op3_v2_gym.py","op3_finance.py",
                  "op3_env.py","op3_gym.py","phase1.py","op3.py", "requirements-ml.txt","requirements.txt"):
            shutil.copyfile(source(f),LOCAL/f)
    with ProcessPoolExecutor(args.workers) as pool:
        if not args.evaluate_only:
            list(pool.map(train,[(a,s,LOCAL) for a,s in JOBS]))
        list(pool.map(evaluate,[(a,s,t,ids,LOCAL) for t in TARGETS for a,s in JOBS]))


if __name__=="__main__":
    main()
