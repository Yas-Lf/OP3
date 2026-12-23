# OP3 v1 environment spec

This file is the shared setup for the OP3 simulated trading environment.
Use it as the source of truth when building, checking, or connecting to the environment.

The cleaned market data is already in `data/clean/`. The environment replays those runs.
It does not connect to live RIT.

## Goal

Build a replay environment in which a policy can trade the OP3 case on recorded runs.

One `run_id` is one episode. The policy acts once per tick. The environment applies fills, fees, limits, the RTM hedge, and settlement, then returns the next state and reward.

## Data

Load:

- `data/clean/options.parquet`
- `data/clean/ticks.parquet`
- `data/clean/news.parquet`
- `data/clean/runs.parquet`

Use only runs with `run_quality != "incomplete"`.
A tick is tradable only when `usable` is True.

News and volatility columns are already aligned to the tick when they were visible.
Do not look ahead.

Greeks in the data are per share. One option contract is 100 shares.

## Case constants

| Item | Value |
|---|---|
| Ticks per episode | 300 (`tick` 0 to 299) |
| Ticks per week | 75 |
| Underlying | RTM |
| Options | RTM48C/P, RTM49C/P, RTM50C/P, RTM51C/P, RTM52C/P |
| Option multiplier | 100 |
| RTM fee | $0.01 per share |
| Option fee | $1.00 per contract |
| RTM max trade | 10,000 shares |
| Option max trade | 100 contracts |
| RTM gross/net limit | 50,000 shares |
| Option gross limit | 2,500 contracts |
| Option net limit | 1,000 contracts |
| Delta band, v1 | hard limit, portfolio delta must stay inside ±7,000 |
| Fill rule | buy at ask, sell at bid |
| Price impact | none |

Tick 0 has no prices. Tick 1 is often unusable. Trading starts on the first usable tick, usually tick 2.

## Decision clock

**One tick is one decision.**

The policy may trade every tick, including doing nothing.

> **Standing rule:** act every tick, but judge a volatility trade over a later horizon.
> A 3-tick window is too short for this case.
> Use **15 ticks** as the first evaluation window.
> Also log outcomes after 3, 15, and 30 ticks so this window can be revised later.
> Do not change the 1-tick action clock when the evaluation window changes.

The environment still returns a reward every tick.
Training or scoring may look ahead. The environment itself stays tick-by-tick.

## Action, v1

Each tick the policy chooses **one** action:

1. Do nothing, or
2. Trade **one option**:
   - option: one of the 10 contracts
   - side: buy or sell
   - size: `1, 5, 10, 25, 50, 100` contracts

Size `0` is the same as doing nothing.

The policy does **not** trade RTM in v1.
After the option trade, the environment hedges with RTM so portfolio delta stays inside ±7,000.

If the chosen action would break a position limit, max trade size, cash/settlement rule, or the delta band, **reject the whole action and do nothing**.

## Hedge, v1

The environment computes portfolio delta from current positions and the current deltas.

It then trades RTM to bring portfolio delta back toward 0, without leaving the ±7,000 band and without breaking the RTM limit.

Use `delta` from implied vol when `implied_vol_reliable` is True.
Otherwise use `delta_announced`.

v1 does not allow the policy to leave the delta band and pay a fine.
That is a later version.

## State

The state is the information available at the current tick, plus the account.

Market:

- `tick`, `week`, ticks remaining
- RTM bid, ask, mid
- for each option: bid, ask, mid, implied vol, reliability flag, delta, gamma, vega, theta
- `announced_vol`
- `next_week_vol_low`, `next_week_vol_high` when visible
- implied vol minus announced vol, when implied vol is reliable

Account:

- position in RTM and in each option
- cash
- NLV
- portfolio delta
- portfolio vega

The state must not include future ticks, future news, or future prices.

## Reward, v1

Reward is **not** raw P&L alone.

Each tick, compute and log these parts separately:

1. **Hedged P&L:** change in marked-to-market NLV after the option trade and RTM hedge, using current mids.
2. **Edge:** volatility edge of the book  
   `sum over options of position_vega * (announced_vol - implied_vol)`  
   Use this only when implied vol is reliable. `position_vega` is in contract units: Greek vega × 100 × contracts.
3. **Risk penalty:** leftover risk, mainly residual delta after the hedge, and how close the book is to the position limits.
4. **Costs:** option fees, RTM fees, and the bid/ask spread paid on fills.

The scalar reward used by the environment is:

```text
reward = hedged_pnl + a * edge - b * residual_delta^2 - c * limit_usage - costs
```

`a`, `b`, and `c` are fixed non-negative weights.
Until they are tuned, use:

- `a = 1`
- `b = 0.01`
- `c = 1`

and keep the four parts in `info` so they can be changed without rebuilding the environment.

At tick 299:

- settle each option at exercise value against the last RTM price
- close RTM at the last RTM price
- include that terminal P&L in the last reward

## Limits and fines

v1 enforces limits as hard rules:

- RTM and option position limits
- max trade size
- delta band ±7,000

The environment does not offer a “break the limit and pay a fine” action in v1.

## Environment API

Provide a Python module with:

```python
env = OP3Env()
state = env.reset(run_id)
state, reward, done, info = env.step(action)
```

`reset(run_id)`:

- loads that run
- starts flat: no positions, cash = 0 unless you document another starting cash
- returns the first state

`step(action)`:

- applies the action or rejects it
- hedges RTM
- advances one tick
- returns `next_state`, `reward`, `done`, `info`

`info` must include:

- whether the action was accepted or rejected
- fill prices and sizes
- hedge trade
- fees
- the four reward parts
- positions, NLV, portfolio delta, portfolio vega
- 3 / 15 / 30 tick outcome logs when those later ticks exist

Also provide a rule-based baseline policy:

- if implied vol is above announced vol, sell that option
- if implied vol is below announced vol, buy that option
- otherwise do nothing
- the environment hedges

## Out of scope for v1

Do not add these until v1 works:

- live RIT trading
- policy-controlled RTM hedge
- breaking the delta band
- trading several options in one tick
- continuous order size
- a website

## Done when

A held-out run can be replayed from start to settlement.
The baseline can trade in the environment.
Final P&L is printed.
No position limit or delta-band rule is broken.
The four reward parts are logged every tick.
