# OP3 · Options trading research

We use recorded RIT Options 3 markets to compare reinforcement learning with a conventional volatility strategy. The next research question is whether RL can improve the expert's portfolio decisions.

## Start here

| Study | What to open |
|---|---|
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

Use `op3.py` followed by the old script name without its extension. For example, `.venv/bin/python op3.py lower_lambda_report --extended` rebuilds the lambda tables from local checkpoints and evaluation files. The [original bot](algorithm/bots/op3_bot_v3.py) and [replay simulator](algorithm/README.md) are bundled in `algorithm/`. The expert benchmark and Phase 3 use its packed recordings for independent replay checks against the project data. No separate checkout is needed.

The simulator lives in `environment/`. Study code lives in `experiments/v1/`, `experiments/v2/`, `experiments/expert/` and `experiments/forecasting/`. Reports and tables stay in `results/`. Local weights and recovery files are Git-ignored under `models/`. A fresh clone includes the findings but needs the local archives to reload trained policies.
