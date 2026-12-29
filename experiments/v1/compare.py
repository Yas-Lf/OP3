"""Compare completed checkpoints on the same validation recordings."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def compare():
    rows = []
    reference = None
    baseline = pd.read_csv(ROOT / "results/baseline_v1/runs.csv")
    baseline = baseline[baseline.split == "validation"].set_index("run_id").sort_index()

    def add(name, frame, steps=0, seed=None, gae=None):
        pnl = frame.final_pnl
        rows.append(dict(model=name, steps=steps, seed=seed, gae=gae, runs=len(frame),
                         mean=pnl.mean(), median=pnl.median(), p10=pnl.quantile(.1),
                         mean_fines=frame.delta_fines.mean(), wins_vs_baseline=int((pnl > baseline.final_pnl).sum())))

    add("baseline-10", baseline)
    for path in sorted((ROOT/"models/runs").glob("*/summary.json")):
        run = path.parent
        config = json.loads((run/"config.json").read_text())
        scores = pd.read_csv(run/"validation.csv").set_index("run_id").sort_index()
        key = (config["dataset"], config["environment"])
        if not scores.index.equals(baseline.index) or (reference is not None and key != reference):
            raise ValueError(f"{run.name}: incompatible comparison cohort")
        reference = key
        params = config["parameters"]
        add(run.name, scores, json.loads(path.read_text())["steps"], params["seed"], params["gae_lambda"])
    return pd.DataFrame(rows).sort_values("mean", ascending=False).round(2)


if __name__ == "__main__":
    table = compare()
    table.to_csv(ROOT/"models/validation.csv", index=False)
    print(table.to_string(index=False))
