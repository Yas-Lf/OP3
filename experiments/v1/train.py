"""Train one Maskable PPO candidate and evaluate it on validation only."""
import argparse
import hashlib
import json
from op3 import source
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import DummyVecEnv

from op3_env import DATA_DIR, V1_SETTINGS, split_of
from op3_gym import TradingEnv, FEATURE_VERSION, DOLLARS

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "models/runs"


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def evaluate(model):
    env = TradingEnv("validation")
    rows = []
    for run in env.ids:
        obs, _ = env.reset(options={"run_id": run})
        done = False
        total = fines = trades = 0
        while not done:
            action, _ = model.predict(obs, deterministic=True, action_masks=env.action_masks())
            obs, reward, done, _, info = env.step(int(action))
            if info["status"] == "rejected":
                raise RuntimeError("Mask disagrees with execution")
            total += reward * DOLLARS
            fines += info["delta_fine"]
            trades += int(info["option_fill"] is not None)
        pnl = info["settlement"]["nlv"]
        np.testing.assert_allclose(total, pnl, atol=1e-6, rtol=0)
        rows.append(dict(run_id=run, final_pnl=pnl, delta_fines=fines, trades=trades))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=131072)
    parser.add_argument("--gae", type=float, default=.97)
    parser.add_argument("--width", type=int, default=128)
    args = parser.parse_args()
    if Path(args.name).name != args.name or args.name in ("", "..") or args.steps < 1:
        parser.error("Use a single directory name and positive step count")
    out = RUNS / args.name
    out.mkdir(parents=True)
    torch.set_num_threads(1)
    env = DummyVecEnv([TradingEnv] * 8)
    ids = env.envs[0].sim.run_ids
    split = {k: [r for r in ids if split_of(r) == k] for k in ("train","validation","test")}
    write(out/"splits.json", split)
    config = dict(gamma=1., gae_lambda=args.gae, seed=args.seed, n_steps=512, batch_size=256,
                  n_epochs=5, learning_rate=.0003, ent_coef=.01, device="cpu",
                  policy_kwargs=dict(net_arch=[args.width]*2))
    files = [DATA_DIR/f"{name}.parquet" for name in ("runs","ticks","options","news")]
    dataset = hashlib.sha256(b"".join(hashlib.sha256(f.read_bytes()).digest() for f in files)).hexdigest()
    for file in ("op3_env.py","op3_gym.py","train.py","op3.py", "requirements-ml.txt","requirements.txt"):
        (out/file).write_bytes(source(file).read_bytes())
    commit = subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip()
    write(out/"config.json", dict(algorithm="MaskablePPO", policy="MlpPolicy", parameters=config,
          requested_steps=args.steps, workers=env.num_envs, git_base=commit, dataset=dataset,
          environment=V1_SETTINGS, features=FEATURE_VERSION, dollars_per_reward=DOLLARS))
    model = MaskablePPO("MlpPolicy", env, verbose=1, **config)
    model.learn(total_timesteps=args.steps)
    model.save(out/"policy.zip")
    scores = evaluate(MaskablePPO.load(out/"policy.zip", device="cpu"))
    scores.to_csv(out/"validation.csv", index=False)
    pnl = scores.final_pnl
    summary = dict(steps=model.num_timesteps, runs=len(scores), mean=pnl.mean(),
                   median=pnl.median(), p10=pnl.quantile(.1), mean_fines=scores.delta_fines.mean(),
                   mean_trades=scores.trades.mean())
    write(out/"summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
