# OP3 model registry

[Project overview](../README.md) · [Expert replay](../results/benchmark_v3/README.md) · [Extended lambda study](../results/lambda_extended/comparison.csv)

## Phase 3 forecasting

[Model settings and feature dictionary](FORECASTING.md) · [Financial results](../results/forecasting/report.md)

## V1 setup

From the repository root, use Python 3.9 and a virtual environment.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-ml.txt pytest
.venv/bin/python -m pytest -q
.venv/bin/python op3.py train ppo-005 --steps 65536 --seed 44 --gae .97
.venv/bin/python op3.py compare
```

Use a fresh name for each trial. Existing directories are protected against overwrite.
The [validation comparison](validation.csv) includes completed local runs only.
Weights and per-run files live under the Git-ignored `models/runs/<name>/`.
Archive the entire directory to transfer a checkpoint. It contains the policy,
settings, base commit, exact source snapshot, dependency specifications, data
fingerprint, split IDs, per-run validation outcomes and summary. Keep the
corresponding cleaned data separately. A fresh clone lacks local weights.
Run comparison on the machine holding the full collection.

## Experiment protocol

- V1 uses 218 training runs, 53 validation runs and 51 reserved test runs.
  The simulator assigns whole run IDs deterministically. Each of eight workers
  shuffles training runs independently without replacement within its own cycle.
  Workers can encounter the same path. Step counts measure transitions, not
  independent market trajectories. Each rollout collects 8 × 512 steps, so the
  requested budget rounds up to a multiple of 4,096.
- The 104 inputs use fixed scales for market, time, portfolio and option features.
  Missing forecasts use a presence indicator. Unreliable implied vol uses
  announced-vol Greeks and a reliability flag. Each transition returns dollar
  P&L divided by 10,000. Gamma is 1. Settlement terminates the episode.
- The first four candidates use two 128-unit layers and 65,536 steps each.
  Compare GAE .97 and .95 within seed 42 (001 and 002) and seed 43 (003 and 004).
  Compare across seeds before selecting a setting. The scores come from the
  reloaded final checkpoint with deterministic masked actions. P10 is the
  10th percentile of terminal P&L. Wins count paired runs above the baseline.
- For a new data batch, preserve the current recordings and manifests. Start
  a separate comparison cohort, regenerate the baseline and rerun reference
  configurations on the same data. The comparison rejects mixed fingerprints
  or different validation IDs. Reserve test evaluation for a frozen candidate.

[First experiment report and feature dictionary](V1_FINDINGS.md) · [Paired validation results](v1-paired-results.csv)

[Phase 1 findings, evidence and reproduction](PHASE_1.md)

[Phase 2 behavioral sample and worked episode](PHASE_2.md)

[V2 execution rules, valuation features and controlled trials](V2.md)

[Hedge replay · zero, minimum intervention and buffered targets](../results/hedging/README.md)
