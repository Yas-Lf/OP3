"""Train a single V2 experiment by market ticks, or score the valuation benchmark."""
import argparse
import json
from op3 import source
import time
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import DummyVecEnv

from op3_finance import fair_value_action
from op3_gym import DOLLARS
from op3_v2_gym import ExperimentEnv, MarketTimeBuffer
from phase1 import PARAMS, ROLLOUT, manifest

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "models/v2"


def evaluate(model, settings):
    env = ExperimentEnv("validation", **settings)
    rows = []
    for run in env.ids:
        x, _ = env.reset(options={"run_id": run})
        total = costs = fines = orders = decisions = 0
        contracts = requests = full_ticks = tick_orders = active_ticks = 0
        budget = settings.get("option_budget", 1)
        before = env.market_ticks
        while True:
            if model is None:
                action = fair_value_action(env.sim, env.sim._state())
            else:
                action = int(model.predict(x, deterministic=True, action_masks=env.action_masks())[0])
            x, reward, done, _, info = env.step(action)
            decisions += 1
            if info["status"] == "rejected":
                raise RuntimeError("Policy selected a masked action")
            fills = info.get("option_fills") or ([info["option_fill"]] if info.get("option_fill") else [])
            orders += len(fills)
            requests += int(bool(fills))
            contracts += sum(f["size"] for f in fills)
            tick_orders += len(fills)
            if info["advanced"]:
                assert tick_orders <= budget
                full_ticks += int(tick_orders == budget)
                active_ticks += int(tick_orders > 0)
                tick_orders = 0
            total += reward*DOLLARS
            costs += info["reward_parts"]["costs"]
            fines += info["delta_fine"]
            if done:
                break
        np.testing.assert_allclose(total, info["settlement"]["nlv"], atol=1e-6, rtol=0)
        rows.append(dict(run_id=run, final_pnl=total, costs=costs, fines=fines, orders=orders,
                         decisions=decisions, market_ticks=env.market_ticks-before,
                         requests=requests, contracts=contracts, full_ticks=full_ticks,
                         active_ticks=active_ticks))
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("--arm", choices="ABCD", default="B")
    p.add_argument("--ticks", type=int, default=25000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--budget", type=int, default=10)
    p.add_argument("--mask-delta", action="store_true")
    p.add_argument("--benchmark", action="store_true")
    args = p.parse_args()
    if Path(args.name).name != args.name or args.name in ("", "..") or min(args.ticks,args.budget)<1:
        p.error("Choose a new folder name and positive budgets")
    execution = args.arm in "BD"
    if not execution and (args.mask_delta or args.budget != 10):
        p.error("Budget and delta switches apply only to arms B and D")
    settings = dict(execution=execution, finance=args.arm in "CD")
    if execution:
        settings.update(direction_lock=False, option_budget=args.budget, mask_delta=args.mask_delta)
    frozen = json.loads((ROOT/"results/phase_1/manifest.json").read_text())
    current = manifest()
    if any(frozen[k] != current[k] for k in ("dataset", "splits")):
        raise ValueError("Phase 1 recording set or splits changed")
    folder = OUT/args.name
    folder.mkdir(parents=True)
    torch.set_num_threads(1)
    for filename in ("op3_env.py", "op3_gym.py", "op3_v2.py", "op3_v2_gym.py", "op3_finance.py",
                     "train_v2.py", "phase1.py", "op3.py", "requirements-ml.txt", "requirements.txt"):
        shutil.copyfile(source(filename), folder/filename)
    (folder/"splits.json").write_text(json.dumps(current["splits"], indent=2))
    start = time.monotonic()
    config = dict(PARAMS, seed=args.seed, gae_lambda=.93)
    model, ticks = None, 0
    if not args.benchmark:
        env = DummyVecEnv([lambda: ExperimentEnv(**settings)]*8)
        model = MaskablePPO("MlpPolicy", env, rollout_buffer_class=MarketTimeBuffer, **config)
        while ticks < args.ticks:
            model.learn(ROLLOUT, reset_num_timesteps=False)
            ticks = sum(e.market_ticks for e in env.envs)
            print(f"{ticks:,} market ticks / {model.num_timesteps:,} decisions", flush=True)
        model.save(folder/"policy.zip")
        model = MaskablePPO.load(folder/"policy.zip", device="cpu")
    spec = ExperimentEnv(**settings)
    report = dict(environment=spec.sim.settings, observation_width=spec.observation_space.shape[0],
                  actions=int(spec.action_space.n), arguments=vars(args), settings=settings, dataset=current["dataset"],
                  algorithm="fair_value" if model is None else "MaskablePPO",
                  params=config if model else None, market_ticks=ticks,
                  decisions=model.num_timesteps if model else 0, training_seconds=time.monotonic()-start)
    (folder/"config.json").write_text(json.dumps(report, indent=2))
    scores = evaluate(model, settings)
    scores.to_csv(folder/"validation.csv", index=False)
    print(scores.mean(numeric_only=True))


if __name__ == "__main__":
    main()
