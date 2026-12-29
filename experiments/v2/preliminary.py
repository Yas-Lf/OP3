"""Reproduce the 25K-market-tick pilot or summarize the 12 local checkpoints."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/v2_preliminary"
ARMS = ("A", "B1", "B2", "C", "D1", "D2")
SEEDS = (42, 43)


def collect(arm, seed, train_missing):
    name = f"prelim-{arm}-{seed}"
    folder = ROOT/"models/v2"/name
    if train_missing and not folder.exists():
        command = [sys.executable, "op3.py", "train_v2", name, "--arm", arm[0], "--seed", str(seed),
                   "--ticks", "25000"]
        if arm.endswith("1"):
            command.append("--mask-delta")
        subprocess.run(command, cwd=ROOT, check=True)

    frozen = json.loads((ROOT/"results/phase_1/manifest.json").read_text())
    cfg = json.loads((folder/"config.json").read_text())
    scores = pd.read_csv(folder/"validation.csv")
    args = cfg["arguments"]
    expected = dict(execution=len(arm)==2, finance=arm[0] in "CD")
    if expected["execution"]:
        expected.update(option_budget=10, mask_delta=arm.endswith("1"))
    assert cfg["settings"] == expected and cfg["algorithm"] == "MaskablePPO"
    assert args["seed"] == seed and args["ticks"] == 25000 and args["arm"] == arm[0]
    assert cfg["params"]["gae_lambda"] == .93 and cfg["params"]["gamma"] == 1
    assert cfg["dataset"] == frozen["dataset"]
    assert json.loads((folder/"splits.json").read_text()) == frozen["splits"]
    assert sorted(scores.run_id) == sorted(frozen["splits"]["validation"])
    assert np.isfinite(scores.drop(columns="run_id")).all().all()
    assert (folder/"policy.zip").is_file() and 25000 <= cfg["market_ticks"] < 25000+4096
    budget = args["budget"] if expected["execution"] else 1
    assert (scores.orders <= budget*scores.market_ticks).all()
    assert (scores.contracts <= 100*scores.orders).all()
    assert (scores.active_ticks <= scores.requests).all()
    assert (scores.requests <= scores.orders).all()
    assert (scores.decisions == scores.requests+scores.market_ticks-scores.full_ticks).all()
    s = scores.sum(numeric_only=True)
    stats = dict(arm=arm, seed=seed, train_ticks=cfg["market_ticks"], train_decisions=cfg["decisions"],
                 train_seconds=cfg["training_seconds"], mean=scores.final_pnl.mean(),
                 median=scores.final_pnl.median(), p10=scores.final_pnl.quantile(.1),
                 profitable=int((scores.final_pnl>0).sum()), fines=scores.fines.mean(),
                 costs=scores.costs.mean(), orders_per_tick=s.orders/s.market_ticks,
                 decisions_per_tick=s.decisions/s.market_ticks,
                 contracts_per_request=s.contracts/s.requests if s.requests else 0,
                 contracts_per_order=s.contracts/s.orders if s.orders else 0,
                 active_pct=100*s.active_ticks/s.market_ticks, full_budget_pct=100*s.full_ticks/s.market_ticks,
                 full_when_active_pct=100*s.full_ticks/s.active_ticks if s.active_ticks else np.nan)
    return stats, scores.assign(arm=arm, seed=seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-missing", action="store_true")
    args = parser.parse_args()
    rows, frames = zip(*(collect(a,s,args.train_missing) for a in ARMS for s in SEEDS))
    runs = pd.DataFrame(rows)
    episodes = pd.concat(frames, ignore_index=True)
    assert episodes.groupby("run_id").market_ticks.nunique().eq(1).all()
    summary = runs.drop(columns="seed").groupby("arm").mean()
    OUT.mkdir(exist_ok=True, parents=True)
    runs.round(4).to_csv(OUT/"runs.csv",index=False)
    episodes.round(8).to_csv(OUT/"validation.csv",index=False)
    summary.round(4).to_csv(OUT/"comparison.csv")
    print(summary.round(2).to_string())


if __name__ == "__main__":
    main()
