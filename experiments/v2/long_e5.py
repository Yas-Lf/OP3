"""Long E5 studies. Training and checkpoint evaluation run in separate processes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
from op3 import source
import pickle
import random

import numpy as np
import pandas as pd
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import DummyVecEnv

from hold_experiment import ROOT, INITIAL, TrainingLog, initialize, replay, settings
from hold_report import rates, check_counts
from hold_sampling import Sampler, REPEATS
from op3_v2_gym import ExperimentEnv, MarketTimeBuffer
from phase1 import PARAMS, ROLLOUT, atomic, record, manifest

TARGETS = (100000, 250000, 500000, 750000, 1000000)
SEEDS = (42, 43, 44, 45)
FIELDS = ("run_id", "_tick", "_market", "_pos", "_cash", "_rtm", "_nlv_log",
          "_done", "_directions", "remaining", "_start")


class Monitor(TrainingLog):
    def _on_rollout_start(self):
        self.profits = []

    def _on_step(self):
        for info in self.locals["infos"]:
            if info.get("settlement") is not None:
                self.profits.append(info["settlement"]["nlv"])
        return super()._on_step()

    @torch.no_grad()
    def _on_rollout_end(self):
        # Recompute the pre-update policy on collected states without sampling.
        b = self.model.rollout_buffer
        masks = b.action_masks.reshape(ROLLOUT, -1).astype(bool)
        obs = torch.as_tensor(b.observations.reshape(ROLLOUT, -1))
        dist = self.model.policy.get_distribution(obs, action_masks=masks).distribution
        n = masks.sum(1)
        free = n > 1
        h = dist.entropy().numpy()[free]
        self.metrics = dict(entropy=float(h.mean()) if h.size else None,
            normalized_entropy=float((h/np.log(n[free])).mean()) if h.size else None,
            forced_decisions=int((~free).sum()), episodes=len(self.profits),
            training_pnl=float(np.mean(self.profits)) if self.profits else None)


def make_env():
    return DummyVecEnv([lambda: ExperimentEnv(**settings("E5"))]*8)


def snapshot(model, log, rows, path):
    stream = io.BytesIO()
    model.save(stream)
    states = [({k:getattr(e.sim,k) for k in FIELDS}, e.pending, e.market_ticks,
               e.np_random.bit_generator.state) for e in model.env.envs]
    bundle = (stream.getvalue(), states, log.track, rows, random.getstate(),
              np.random.get_state(), torch.get_rng_state())
    atomic(path, pickle.dumps(bundle))


def restore(path):
    # Trusted local study files only. Preserve mid-tick orders and outstanding masks.
    policy, states, track, rows, py, rng, pt = pickle.loads(path.read_bytes())
    env = make_env()
    model = MaskablePPO.load(io.BytesIO(policy), env=env, force_reset=False, device="cpu")
    for e,(fields,pending,ticks,state) in zip(env.envs,states):
        e.sim.reset(fields["run_id"])
        vars(e.sim).update(fields)
        e.pending, e.market_ticks = pending, ticks
        e.np_random.bit_generator.state = state
    log = Monitor()
    log.track = track
    random.setstate(py)
    np.random.set_state(rng)
    torch.set_rng_state(pt)
    return model,log,rows


def advance(model, log):
    model.learn(ROLLOUT, reset_num_timesteps=False, callback=log)
    metrics = {}
    for key in ("approx_kl","clip_fraction","explained_variance","value_loss"):
        value = model.logger.name_to_value["train/"+key]
        metrics[key] = float(value) if np.isfinite(value) else None
    return dict(market_ticks=sum(e.market_ticks for e in model.env.envs),
                decisions=model.num_timesteps, rollouts=model.num_timesteps//ROLLOUT,
                ppo_epochs=model._n_updates, gradient_steps=model._n_updates*ROLLOUT//model.batch_size,
                **metrics, **log.metrics, **{("interval_"+k):v for k,v in log.interval().items()})


def train(job):
    local,seed,lam,resume = job
    torch.set_num_threads(1)
    folder = local/f"E5-{seed}"
    folder.mkdir(exist_ok=resume)
    path = folder/"latest.pkl"
    if resume and path.exists():
        model,log,rows = restore(path)
    else:
        model = MaskablePPO("MlpPolicy",make_env(),seed=seed,gae_lambda=lam,
                            rollout_buffer_class=MarketTimeBuffer,**PARAMS)
        initial = initialize(model,settings("E5"),INITIAL["E5"])
        record(folder/"initial.json",initial)
        log,rows = Monitor(),[]
    ticks = rows[-1]["market_ticks"] if rows else 0
    for target in TARGETS:
        if ticks >= target:
            continue
        while ticks < target:
            rows.append(advance(model,log))
            ticks = rows[-1]["market_ticks"]
            if ticks >= target:
                stream = io.BytesIO()
                model.save(stream)
                atomic(folder/f"{target}.zip",stream.getvalue())
            if len(rows)%25 == 0 or ticks >= target:
                snapshot(model,log,rows,path)
                atomic(folder/"training.csv",pd.DataFrame(rows).to_csv(index=False).encode())
                print(seed,ticks,model.num_timesteps,flush=True)


def evaluate(job):
    local,seed,target,split,ids,temp,repeat = job
    sampler = Sampler(temp,repeat,ids) if temp else None
    scores = replay(("E5",seed,target,ids,local),sampler,split=split)
    check_counts(scores)
    assert sorted(scores.run_id)==sorted(ids)
    return scores.assign(split=split,temperature=temp,repeat=repeat)


def report(data,folder,target):
    keys = ["target","seed","split","temperature","repeat"]
    rows = []
    for values,g in data.groupby(keys):
        c = g.sum(numeric_only=True)
        rows.append(dict(zip(keys,values),**rates(c),pnl=g.pnl.mean(),p10=g.pnl.quantile(.1),
                         fines=g.fines.mean(),costs=g.rtm_cost.mean()+g.option_cost.mean(),
                         orders_per_active=c.orders/c.active if c.active else np.nan))
    runs = pd.DataFrame(rows)
    gap = runs.pivot(index=["target","seed","temperature","repeat"],columns="split",values="pnl")
    gap["train_minus_validation"] = gap.train-gap.validation
    for name,frame in (("episodes",data),("runs",runs),("gap",gap.reset_index())):
        atomic(folder/f"{target}_{name}.csv",frame.to_csv(index=False).encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["train","resume","evaluate"])
    parser.add_argument("--lam",type=float,default=.93)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--target",type=int,choices=TARGETS)
    args = parser.parse_args()
    if not 0 <= args.lam <= 1 or args.workers < 1 or (args.target and args.mode!="evaluate"):
        parser.error("Invalid lambda, worker count or evaluation target")
    local = ROOT/"models/v2/long_e5"/str(args.lam)
    frozen = json.loads((ROOT/"results/phase_1/manifest.json").read_text())
    m = manifest()
    for k in ("dataset","splits","train_sample"):
        if m[k]!=frozen[k]:
            raise ValueError("Phase 1 cohort mismatch")
    for name in ("long_e5","hold_experiment","hold_sampling","hold_report","op3_v2","op3_v2_gym","op3_finance"):
        m["sources"][name+".py"] = hashlib.sha256(source(name+".py").read_bytes()).hexdigest()
    config = dict(dataset=m["dataset"],sources=m["sources"],train=m["train_sample"],
                  validation=m["splits"]["validation"],seeds=list(SEEDS),targets=list(TARGETS),
                  settings=settings("E5"),initial=INITIAL["E5"],params=dict(PARAMS,gae_lambda=args.lam))
    if args.mode=="train":
        local.mkdir(parents=True)
        record(local/"config.json",config)
    elif json.loads((local/"config.json").read_text())!=config:
        raise ValueError("Study settings or source changed")
    with ProcessPoolExecutor(args.workers) as pool:
        if args.mode!="evaluate":
            list(pool.map(train,[(local,s,args.lam,args.mode=="resume") for s in SEEDS]))
            return
        for t in ([args.target] if args.target else TARGETS):
            jobs = [(local,s,t,split,config[split],temp,r) for s in SEEDS
                    for split in ("train","validation") for temp in (0.,.5,1.)
                    for r in range(REPEATS if temp else 1)]
            report(pd.concat(pool.map(evaluate,jobs),ignore_index=True),local,t)


if __name__=="__main__":
    main()
