"""Phase 1. Run from the repo root. Resume only trusted local checkpoints."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import hashlib
import json
from op3 import source
import os
from pathlib import Path
import pickle
import random
import shutil
import time

import numpy as np
import pandas as pd
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import DummyVecEnv

from op3_env import DATA_DIR, V1_SETTINGS, split_of, OP3Env
from op3_gym import TradingEnv, DOLLARS, FEATURE_VERSION

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "models/phase_1"
LAMBDAS = (.90, .93, .95, .97, .99)
SEEDS = range(42, 47)
BUDGETS = (65536, 125000, 250000, 500000, 1000000)
ROLLOUT = 512 * 8
TARGETS = tuple(round(n / ROLLOUT) * ROLLOUT for n in BUDGETS)
PARAMS = dict(gamma=1., n_steps=512, batch_size=256, n_epochs=5, learning_rate=.0003,
              ent_coef=.01, device="cpu", policy_kwargs=dict(net_arch=[128, 128]))


def atomic(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(data)
    temp.replace(path)


def record(path, obj):
    atomic(path, (json.dumps(obj, indent=2) + "\n").encode())


def manifest():
    ids = OP3Env().run_ids
    splits = {s: [r for r in ids if split_of(r) == s] for s in ("train", "validation", "test")}
    # Fixed sample of training markets for a comparable evaluation budget.
    train = random.Random(2026).sample(splits["train"], len(splits["validation"]))
    files = [DATA_DIR / (s + ".parquet") for s in ("runs", "ticks", "options", "news")]
    fingerprint = hashlib.sha256(b"".join(hashlib.sha256(f.read_bytes()).digest() for f in files))
    sources = ["phase1.py", "op3_env.py", "op3_gym.py", "op3.py", "requirements-ml.txt", "requirements.txt"]
    return dict(dataset=fingerprint.hexdigest(), splits=splits, train_sample=train,
                sources={f: hashlib.sha256(source(f).read_bytes()).hexdigest() for f in sources},
                environment=V1_SETTINGS, features=FEATURE_VERSION, dollars=DOLLARS,
                parameters=PARAMS, instances=8, seeds=list(SEEDS), lambdas=list(LAMBDAS),
                requested=list(BUDGETS), checkpoints=list(TARGETS))


def save(model, env, folder):
    folder.mkdir(exist_ok=True)
    model.save(folder/"policy.zip")
    states = []
    for e in env.envs:
        sim = e.sim
        fields = ("run_id", "_tick", "_market", "_pos", "_cash", "_rtm", "_nlv_log", "_done")
        states.append(({k: getattr(sim, k) for k in fields}, e.pending, e.np_random.bit_generator.state))
    state = (states, random.getstate(), np.random.get_state(), torch.get_rng_state())
    atomic(folder/"resume.pkl", pickle.dumps(state))


def restore(folder, env):
    model = MaskablePPO.load(folder/"policy.zip", env=env, force_reset=False, device="cpu")
    states, py, np_state, pt = pickle.loads((folder/"resume.pkl").read_bytes())
    for e, (fields, pending, rng) in zip(env.envs, states):
        e.sim.reset(fields["run_id"])
        vars(e.sim).update(fields)
        e.pending = pending
        e.np_random.bit_generator.state = rng
    random.setstate(py)
    np.random.set_state(np_state)
    torch.set_rng_state(pt)
    return model


def score(model, split, ids):
    # Predict in batches. Remove finished episodes without stepping them again.
    active = []
    for run in ids:
        env = TradingEnv(split)
        obs, _ = env.reset(options={"run_id": run})
        active.append((env, obs, dict(run_id=run, split=split, final_pnl=0., fines=0., costs=0., trades=0)))
    rows = []
    while active:
        masks = np.stack([e.action_masks() for e, _, _ in active])
        actions, _ = model.predict(np.stack([x for _, x, _ in active]), deterministic=True, action_masks=masks)
        remaining = []
        for (env, _, row), action in zip(active, actions):
            obs, reward, done, _, info = env.step(action)
            if info["status"] == "rejected":
                raise RuntimeError("Mask rejected")
            row["final_pnl"] += reward * DOLLARS
            row["fines"] += info["delta_fine"]
            row["costs"] += info["reward_parts"]["costs"]
            row["trades"] += int(info["option_fill"] is not None)
            if done:
                np.testing.assert_allclose(row["final_pnl"], info["settlement"]["nlv"], atol=1e-6, rtol=0)
                rows.append(row)
            else:
                remaining.append((env, obs, row))
        active = remaining
    return pd.DataFrame(rows)


def trial(job):
    base, seed, lam, target, train, valid = job
    torch.set_num_threads(1)
    run = base / f"lambda-{lam:.2f}" / f"seed-{seed}"
    run.mkdir(parents=True, exist_ok=True)
    dest = run / str(target)
    if dest.exists():
        return
    started = time.monotonic()
    env = DummyVecEnv([TradingEnv]*8)
    candidates = [p for p in run.iterdir() if p.name.isdigit() and int(p.name) < target]
    if candidates:
        model = restore(max(candidates, key=lambda p: int(p.name)), env)
    else:
        model = MaskablePPO("MlpPolicy", env, seed=seed, gae_lambda=lam, **PARAMS)
    stage = run / ".building"
    while model.num_timesteps < target:
        model.learn(min(target-model.num_timesteps, 65536), reset_num_timesteps=False)
        record(run/"progress.json", dict(steps=model.num_timesteps, target=target, updated=time.time()))
    if model.num_timesteps != target:
        raise ValueError("Expected a whole PPO rollout")
    save(model, env, stage)
    loaded = MaskablePPO.load(stage/"policy.zip", device="cpu")
    frames = [score(loaded, "train", train), score(loaded, "validation", valid)]
    pd.concat(frames).to_csv(stage/"scores.csv", index=False)
    rows = []
    for df in frames:
        pnl = df.final_pnl
        rows.append(dict(seed=seed, gae=lam, steps=target, split=df.split.iloc[0], runs=len(df),
                         mean=pnl.mean(), median=pnl.median(), p10=pnl.quantile(.1),
                         fines=df.fines.mean(), costs=df.costs.mean(), trades=df.trades.mean()))
    record(stage/"summary.json", rows)
    stage.rename(dest)
    print(f"{dest.relative_to(base)} validation ${rows[1]['mean']:,.0f} in {time.monotonic()-started:.1f}s", flush=True)


def report(base):
    rows = [r for p in base.glob("lambda-*/seed-*/[0-9]*/summary.json") for r in json.loads(p.read_text())]
    if not rows:
        return
    frame = pd.DataFrame(rows).sort_values(["steps","gae","seed","split"])
    atomic(base/"progress.csv", frame.to_csv(index=False).encode())
    group = frame.groupby(["steps","gae","split"]).agg(
        seeds=("seed","size"), mean=("mean","mean"), seed_sd=("mean","std"),
        avg_p10=("p10","mean"), fines=("fines","mean"), costs=("costs","mean"), trades=("trades","mean"))
    atomic(base/"comparison.csv", group.round(2).to_csv().encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3, choices=range(1,6))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT/"runner.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    m = manifest()
    path = OUT/"manifest.json"
    if path.exists() and json.loads(path.read_text()) != m:
        raise RuntimeError("Data, code or settings changed. Preserve this cohort and use a new directory.")
    record(path, m)
    for file in m["sources"]:
        shutil.copyfile(source(file), OUT/file)
    print(f"Phase 1 PID {os.getpid()} started", flush=True)
    report(OUT)
    with ProcessPoolExecutor(args.workers) as pool:
        for target in TARGETS:
            jobs = [(OUT, seed, lam, target, m["train_sample"], m["splits"]["validation"])
                    for seed in SEEDS for lam in LAMBDAS]
            for _ in pool.map(trial, jobs):
                report(OUT)
            from phase1_charts import plot
            plot(OUT)
    print("Phase 1 complete", flush=True)


if __name__ == "__main__":
    main()
