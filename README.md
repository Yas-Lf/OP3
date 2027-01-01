# OP3 · Options trading research

We use recorded RIT Options 3 markets to compare reinforcement learning with a conventional volatility strategy. The next research question is whether RL can improve the expert's portfolio decisions.

## Current reference · V4

[V4](algorithm/bots/op3_bot_v4.py) averaged **$994,763** over 84 recorded validation markets with one plan per tick and immediate fills. See [offline validation](algorithm/README.md#offline-validation) and the [component study](results/v4_ablation/README.md). Live RIT performance remains unverified.

## Historical Phase 4 decision

Phase 4 used the Phase 3 forecast and optimizer as its reference. They averaged **$904,481** across 84 validation simulations under immediate fills. Early convergence often continued, but all eight waiting rules lost money relative to switching normally. None of the 24 alternative optimizer settings or rules showed a reliable gain.

The next research question is whether RL can adjust the optimizer’s assumptions each tick better than the fixed reference. State and action design are pending review. The execution stress tests are archived separately from this decision and live execution work is deferred.

## Start here

| Study | What to open |
|---|---|
| Phase 4D–G · Sizing, optimizer and execution | [Decision report](results/controls/README.md) · [Study protocol](experiments/controls/README.md) |
| Phase 4A–C · Convergence and timing | [Results for review](results/dynamics/README.md) · [Study plan and reproduction](experiments/dynamics/README.md) |
| Phase 3 · Supervised forecasting | [Financial findings](results/forecasting/report.md) · [Models, audit and reproduction](models/FORECASTING.md) |
| Expert benchmark | [Replay results and execution risks](results/benchmark_v3/README.md) · [Offline adapter](experiments/expert/benchmark_v3.py) |
| Standalone RL | [Lambda comparison](results/lambda_extended/comparison.csv) · [Training through 1M ticks](results/long_e5/README.md) |
| Decisions within a tick | [Worked example](models/PHASE_2.md) · [Tick-by-tick HTML](results/phase_2/example.html) |
| Earlier experiments | [Model registry](models/README.md) · [V1](models/PHASE_1.md) · [V2](models/V2.md) |
| Simulation | [Trading rules](environment/ENVIRONMENT_SPEC.md) · [Data and splits](data/README.md) |

On the same 53 validation markets, E5 at 250K ticks with λ = 0.60 and temperature 0.5 averaged $123,023 across four seeds. The expert averaged $800,746 under immediate fills with its own hedging and order budget. Execution constraints differ, so the gap includes differences in both strategy and execution.

## Run from the repository root

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-ml.txt pytest
.venv/bin/python op3.py --help
.venv/bin/python -m pytest -q
```

Rebuild both Phase 4 charts and financial comparisons from the committed tables without training or local model weights.

```sh
.venv/bin/python op3.py market_dynamics --report-only
.venv/bin/python op3.py control_report
```

Use `op3.py` followed by the script name without its extension. For example, `.venv/bin/python op3.py lower_lambda_report --extended` rebuilds the lambda tables from local checkpoints and evaluation files. The [current bot](algorithm/bots/op3_bot_v4.py) and [replay simulator](algorithm/README.md) are bundled in `algorithm/`. The expert benchmark and Phase 3 use its packed recordings for independent replay checks against the project data. No separate checkout is needed.

The simulator lives in `environment/`. Study code lives under [experiments](experiments/), grouped by research question. Reports and tables stay in `results/`. Local weights and recovery files are Git-ignored under `models/`. A fresh clone includes the findings but needs the local archives to reload trained policies.
