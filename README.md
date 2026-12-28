# OP3

Cleaned recordings of the RIT Options 3 (Trading Volatility) case: 498 runs of 300 ticks, with implied vol and Greeks for every option.

## Choose a dataset

Training and evaluation default to **`data/clean`**, the frozen V1 snapshot of 331 recordings (322 usable). Keep this default for matched V1 and V2 comparisons.

**`data/expanded`** contains the same 322 usable runs plus 176 new runs. It is a separate full dataset. Do not concatenate the two directories. To opt into expanded replay from the repository root, use `OP3Env(data_dir="data/expanded")` from `op3_env`.

## Load the expanded data

```
pip install -r requirements.txt
```

```python
import pandas as pd

o = pd.read_parquet("data/expanded/options.parquet")
o = o[o.usable]
```

| `run_quality` | Runs | Meaning |
|---|---|---|
| complete | 433 | every tick from 2 to 299 is usable |
| minor_gaps | 65 | 1 to 5 ticks lost |

37 recordings were left out: 9 incomplete ones and 28 whose recorder saved some prices one tick early. They are listed in `data/expanded/excluded.csv`.

Split training and test data by `run_id`, not by row. Rows from one run are closely related, so mixing them gives scores that look better than they are.

## Files in `data/expanded`

| File | One row per |
|---|---|
| `options.parquet` | run, tick and option (1,491,860 rows) |
| `ticks.parquet` | run and tick, including lost ticks (149,400 rows) |
| `news.parquet` | news item |
| `runs.parquet`, `audit.csv` | run, with its quality |
| `excluded.csv` | recording left out, with the reason |
| `AUDIT.md` | summary of every problem found |
| `securities.json` | contract details that never change |

## Main columns in `options.parquet`

| Column | Meaning |
|---|---|
| `run_id`, `week`, `tick` | which run, week 1 to 4, tick 0 to 299 |
| `option`, `strike`, `call_put` | contract; C = call, P = put |
| `bid`, `ask`, `mid`, `last` | option prices |
| `rtm_price` | midpoint of the RTM bid and ask |
| `announced_vol` | current week's volatility from the news, as a number (0.17 = 17%) |
| `next_week_vol_low`, `next_week_vol_high` | forecast range; blank until that news is visible, and again once the new week starts |
| `implied_vol` | from the option midpoint |
| `implied_vol_reliable` | True exactly when `implied_vol` has a number |
| `delta`, `gamma`, `vega`, `theta` | Greeks from `implied_vol`; blank when it is blank |
| `delta_announced`, ... | same Greeks from `announced_vol` |
| `usable` | False when a price is missing or the tick changed during the recording |

Greeks are Black-Scholes with a 0% rate and 240 trading days per year. They are per share (a contract is 100 shares), theta is per trading day (15 ticks) and vega is per 1 vol point.

## Things to know

- News appears one tick after its stamp. The volatility columns use the tick when it was really visible, so they do not look ahead.
- 176 of the runs come from the team file `consolidated.zip`; their `source_file` in `runs.parquet` starts with `consolidated:`.
- RIT shows no prices at tick 0, and often none at tick 1.
- `implied_vol` is blank when the price is missing, or too close to the option's minimum value to give a reliable number.

## Add new runs

```
python scripts/op3_clean_v5.py --raw FOLDER
```

It reads `.jsonl.gz`, `.sqlite` and `consolidated.zip` recordings, skips runs recorded twice, never changes them, and only cleans runs that are not in `data/expanded` yet.

## Train and compare policies

See [the model registry](models/README.md) for setup, data splits, checkpoints
and validation results. The replay simulator can still run without PyTorch.

[First four PPO experiments, feature dictionary and findings](models/V1_FINDINGS.md)

[Phase 1 findings and learning curves](models/PHASE_1.md)
