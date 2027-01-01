# OP3-Algo

[V4](bots/op3_bot_v4.py) is the current bot. Run the commands below from the algorithm folder. The [V3 snapshot](../experiments/expert/op3_bot_v3.py) is retained only for historical experiments. Live REST execution also needs requests.

### Offline validation

    python bots/backtest.py bots/op3_bot_v4.py --split validation --jobs 4

[Teammate findings](bots/V4_FINDINGS.md) · [Ablation study](../results/v4_ablation/README.md)

A simulator that replays the 498 recorded RIT Options 3 runs in a random order, to test trading algorithms.
It never invents prices: every quote is one that was recorded.

## Start

```bash
pip install -r requirements.txt
```

```bash
python -m op3sim
```

The dashboard opens at http://localhost:9999. Press **Start**. It shows the live P&L, the portfolio delta against its
band, and the RTM shares and option contracts held.

## Connect an algorithm

### 1. Through the API, like RIT

The simulator answers the same calls as the RIT client, on the same port. An algorithm written for
`http://localhost:9999/v1` connects unchanged. Close the RIT client first, or use `--port`.

| Call | |
|---|---|
| `GET /v1/case`, `/trader`, `/limits`, `/news` | |
| `GET /v1/securities`, `/securities/book`, `/securities/history` | |
| `GET`, `POST /v1/orders`, `GET`, `DELETE /v1/orders/{id}`, `POST /v1/commands/cancel` | market and limit orders |

The case status is `STOPPED` for 3 seconds between two runs, then `ACTIVE` again at tick 0, so loop over runs instead of
exiting at the end of the first one. See [examples/api_algo.py](examples/api_algo.py).

To make the clock wait for your algorithm, send `POST /sim/step`: each call plays exactly one tick.

### 2. As a Python file, for fast tests

Write a file with `on_tick(sim)`; see [examples/strategy.py](examples/strategy.py).

```bash
python -m op3sim examples/strategy.py --speed 5 --autostart
```

```bash
python -m op3sim examples/strategy.py --fast --out results.csv
```

The first shows it on the dashboard. The second plays all 498 runs without it, in seconds, and prints the statistics.

| In `on_tick(sim)` | |
|---|---|
| `sim.tick`, `sim.week`, `sim.run_id` | |
| `sim.rtm.bid`, `.ask`, `.mid` | |
| `sim.options["RTM50C"]` | `.bid .ask .mid .strike .kind .implied_vol .delta .gamma .vega .theta`, and `.delta_announced` etc. `None` where the recording is blank |
| `sim.announced_vol`, `sim.next_week_vol`, `sim.news` | only what was visible at that tick |
| `sim.position("RTM")`, `sim.portfolio_delta`, `sim.nlv`, `sim.cash` | `nlv` is the P&L; each run starts at 0 |
| `sim.buy(ticker, n)`, `sim.sell(ticker, n, limit=1.25)` | returns the order, with `.ok` and `.reason` |
| `sim.target("RTM", -4000)` | trades to that position, in several orders if needed |
| `sim.open_orders`, `sim.cancel(id)`, `sim.cancel_all()` | |

## Useful options

| Option | |
|---|---|
| `--seed 42` | same random order again; the seed is printed at every start |
| `--runs 20` | stop after 20 runs |
| `--split train` | or `validation`, `test`: tune on some runs, judge on others |
| `--run dabf1cd5` | replay one run |
| `--fine-rate 0` | no delta fine; the default 0.10 is 10% per second |
| `--delta-band 7000`, `--delta-from announced` | band size, and volatility used for the option deltas |

`python -m op3sim --help` lists the rest.

## Rules

- Each run is played once, in random order, before any run comes back.
- Market orders fill in full at the recorded bid or ask, and do not move the price. The recordings hold no order book
  sizes, so `bid_size` and `ask_size` are just the maximum order size.
- A limit order that waits fills at its own price once the quote reaches it.
- Fees: $0.01 per RTM share, $1 per contract. Order size: 10,000 shares, 100 contracts.
- Limits: 50,000 RTM shares; options 2,500 contracts gross, 1,000 net. Orders beyond them are refused.
- Delta band: ±7,000 shares. Leaving it does not block orders but costs 10% per second: every tick, $0.10 for each
  share of delta outside the band. At a delta of 10,000 that is 3,000 x 0.10 = $300 per tick, taken from the P&L.
  A tick is one second in RIT, so the fine per run is the same at every replay speed.
- Option deltas come from the implied volatility, or from the announced one where the implied one is blank.
- No trades on the few ticks the recorder lost, nor before the first price. Options stop trading after tick 298, because
  the price that settles them is visible at 299.
- After tick 299 options pay their intrinsic value and RTM closes at its last price, without fees.

## Data

`op3sim/data/runs.npz` (34 MB) holds the prices, Greeks and news of `data/clean`. To rebuild it after cleaning new runs:

```bash
pip install pandas pyarrow
```

```bash
python -m op3sim.pack data/clean
```

## Tests

```bash
python -m pytest tests
```
