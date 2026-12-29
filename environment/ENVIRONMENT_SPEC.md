# OP3 v1 environment spec

This file is the shared setup for the OP3 simulated trading environment.
Use it as the source of truth when building, checking, or connecting to the environment.

The cleaned market data is already in `data/clean/`. The environment replays those runs.
It does not connect to live RIT.

## Goal

Build a replay environment in which a policy can trade the OP3 case on recorded runs.

One `run_id` is one episode. The policy acts once per usable tick. The environment applies fills, fees, limits, the RTM hedge, and settlement, then returns the next state and reward.

## Data

Load:

- `data/clean/options.parquet`
- `data/clean/ticks.parquet`
- `data/clean/news.parquet`
- `data/clean/runs.parquet`

Use only runs with `run_quality != "incomplete"`.
That includes `complete` runs and `minor_gaps` runs.
A `minor_gaps` run may have a few ticks where `usable` is False.

A tick is tradable only when `usable` is True.
Tick 0 has no prices. Tick 1 is often unusable. Trading starts on the first usable tick, usually tick 2.

News and volatility columns are already aligned to the tick when they were visible.
Do not look ahead.

Greeks in the data are per share. One option contract is 100 shares.
`announced_vol` and `implied_vol` are decimals: `0.17` means 17%.
`vega` is dollars per share for a 1 vol-point move, so a move from `0.17` to `0.18`.

## Units

Keep these units everywhere in the environment:

| Quantity | Unit |
|---|---|
| `announced_vol`, `implied_vol` | decimal, `0.17` = 17% |
| vol gap used in the edge | vol points, `100 * (announced_vol - implied_vol)` |
| Greek `delta`, `vega`, `gamma`, `theta` | per share |
| option position | contracts, long positive |
| RTM position | shares, long positive |
| `position_vega` | dollars per 1 vol point: Greek `vega` × 100 × contracts |
| cash, NLV, fees, P&L, reward | dollars |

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
| RTM max trade | 10,000 shares per order |
| Option max trade | 100 contracts |
| RTM gross/net limit | 50,000 shares |
| Option gross limit | 2,500 contracts |
| Option net limit | 1,000 contracts |
| Delta band, v1 | ±7,000 after hedging, with recovery rules and fines below |
| Fill rule | buy at ask, sell at bid |
| Price impact | none |
| Starting cash | 0 |
| Cash limit | none; cash may go negative |

Option gross is the sum of absolute option positions.
Option net is the sum of signed option positions.
RTM gross and net are both the absolute RTM share position.

## Marks, cash, and NLV

Mark RTM and each option at the current mid.

```text
NLV = cash
    + RTM_position * RTM_mid
    + sum over options of option_position * option_mid * 100
```

A fill changes cash by the fill price times size times multiplier, then subtracts the fee.
Buying spends cash. Selling adds cash.
There is no cash or buying-power check in v1.

The bid/ask spread paid on a fill is:

```text
spread_cost = abs(fill_price - mid) * size * multiplier
```

`costs` on a tick are the option fees, the RTM fees, and those spread costs.

## Decision clock

**One tick is one decision.**

The policy may trade every usable tick, including doing nothing.

> **Standing rule:** act every tick, but judge a volatility trade over a later horizon.
> A 3-tick window is too short for this case.
> Use **15 ticks** as the first evaluation window.
> Also log outcomes after 3, 15, and 30 ticks so this window can be revised later.
> Do not change the 1-tick action clock when the evaluation window changes.

The environment still returns a reward every tick.
Only retrospective evaluation may read future outcomes. Never expose them to the acting policy.

## Unusable ticks

On a tick with `usable` False:

- ignore the policy action
- do not trade options
- do not hedge
- keep positions unchanged
- carry forward the last usable tick's bids, asks, mids, vols, and Greeks for marks and state
- if no usable tick has appeared yet, leave market prices empty and keep NLV equal to cash

The clock still advances by one tick.
`info` must record that the tick was unusable and that the action was skipped.
Use carried marks and Greeks until quotes resume. The transition into a usable tick includes the price change since the last usable mark.

If tick 299 is unusable, settle with the last usable `rtm_last`.

## Action, v1

Each usable tick the policy chooses **one** action:

1. Do nothing, or
2. Trade **one option**:
   - option: one of the 10 contracts
   - side: buy or sell
   - size: `1, 5, 10, 25, 50, 100` contracts

Size `0` is the same as doing nothing.

The policy does **not** trade RTM in v1.
After the option trade, the environment hedges with RTM.

Reject the whole action and do nothing when any of these is true:

- the size is not in the allowed set
- the option trade would break the option max trade, option gross limit, or option net limit
- the tick is later than the last option trading tick (default 298)
- the absolute post-hedge delta exceeds 7,000 and is at least as large as it would be after hedging without the option trade

Check the delta band **after** the hedge, not before it.
A 100-contract option trade can move delta by as much as 10,000. That trade is legal when the hedge can bring delta back inside the band.

There is no cash or settlement reject rule in v1.
Do nothing is always accepted on a usable tick. The hedge still runs after do nothing, because delta drifts as prices change.

If the action is rejected, treat the tick as do nothing: keep the old option positions, then hedge.

## Hedge, v1

The environment computes portfolio delta from current positions and the current deltas.

Use `delta` from implied vol when `implied_vol_reliable` is True.
Otherwise use `delta_announced`.
Use the same rule for gamma, vega, and theta when those Greeks are needed.

Target RTM trade: the whole-share order that brings portfolio delta closest to 0.

The hedge may send several RTM orders in the same tick.
Each RTM order is at most 10,000 shares, filled at the bid or ask, with the RTM fee.
Keep sending orders until portfolio delta is as close to 0 as a whole-share trade can make it, or until the next order would break the 50,000 share RTM limit.

When drift exhausts RTM capacity, allow a trade that strictly reduces absolute
post-hedge delta even if it cannot restore compliance in one tick. Holding remains
available. Charge the remaining excess as described under Limits and fines.

## State

The state is the information available at the current tick, plus the account.

Market:

- `tick`, `week`, ticks remaining, `usable`
- RTM bid, ask, mid, `rtm_last`
- for each option: bid, ask, mid, implied vol, reliability flag, delta, gamma, vega, theta
- `announced_vol`
- `next_week_vol_low`, `next_week_vol_high` when visible
- implied vol minus announced vol, when implied vol is reliable

On an unusable tick, market fields are the carried-forward values from the last usable tick, and `usable` is False.

Account:

- position in RTM and in each option
- cash
- NLV
- portfolio delta
- portfolio vega

Portfolio delta and portfolio vega use the Greek rule in the hedge section.
`position_vega` for one option is Greek vega × 100 × contracts.
Portfolio vega is the sum of `position_vega` over the 10 options.

The state must not include future ticks, future news, or future prices.

## Reward, v1

Default reward is the change in NLV from the start of this tick to the start
of the next tick, or to settled cash on tick 299. Summing undiscounted rewards
from a flat reset gives final P&L. The 3, 15 and 30 tick windows never enter reward.

1. **Hedged P&L** includes option fills, automatic hedges, fees, spread and delta fines exactly once.

2. **Edge:** volatility edge of the book, in dollars.

   ```text
   edge = sum over options of position_vega * 100 * (announced_vol - implied_vol)
   ```

   Include an option only when its implied vol is reliable. Otherwise that option adds 0.
   The factor 100 converts the decimal vol gap into vol points, matching `vega`.
3. **Risk penalty:** leftover risk after the hedge.

   ```text
   residual_delta = portfolio delta after the hedge
   limit_usage = max(
       abs(RTM_position) / 50000,
       option_gross / 2500,
       abs(option_net) / 1000
   )
   risk_penalty = b * residual_delta^2 + c * limit_usage
   ```

   `limit_usage` is 0 on a flat book and 1 when any position limit is fully used.
4. **Costs:** option fees, RTM fees, and the bid/ask spread paid on fills.
   Log `costs` every tick. Do not subtract them again in the scalar reward.

The default weights are `a = b = c = 0`. Edge is diagnostic only and nonzero
`a` is unsupported. Existing experimental settings for nonnegative `b` and `c`
subtract the risk penalty from hedged P&L and change the objective.
The cash fine is separate from this optional penalty and from transaction costs.

## Settlement

Tick 299 is the last tick. Option orders stop at 298. On tick 299 hedge if usable, charge any delta fine, then settle as follows.

- let `S` be `rtm_last` on tick 299 if that tick is usable, otherwise the last usable `rtm_last`
- cash-settle each option at exercise value against `S`:
  - call: `max(S - strike, 0)`
  - put: `max(strike - S, 0)`
- cash from one option contract is exercise value × 100 × signed position
- close RTM at `S`
- there is no extra settlement fee and no bid/ask spread on this close-out
- set all positions to 0

Settlement NLV is the cash left after that close-out.
The last `hedged_pnl` is:

```text
hedged_pnl = settlement_NLV - NLV_at_start_of_tick_299
```

That already includes the move from the mid marks to settlement.
Do not add the full settlement value on top of the mid-marked NLV.

`done` is True after tick 299 is settled.

## Limits and fines

Order and position limits are hard constraints. The OP3 case brief specifies a
per-second fine on excess delta. Each replay tick represents one second.
After the automatic hedge and before settlement, deduct from cash

```text
delta_fine = fine_rate * max(0, abs(portfolio_delta) - delta_band)
```

Use the case brief default `fine_rate = 0.10` unless the instructor supplies
another rate. The recordings do not establish the server rate. Use zero to
reproduce the previous no-fine baseline. On missing ticks use carried delta
as an estimate. The tick 298 cutoff and final automatic hedge are replay
conventions. The brief does not establish exact final order timing.

## Environment API

Provide a Python module with:

```python
env = OP3Env()
state = env.reset(run_id)
mask = env.action_masks()
action = env.actions[0]  # hold, or choose any index where mask is True
state, reward, done, info = env.step(action)
```

The default action table has 121 entries. Index 0 holds, followed by each
option in `OPTIONS` order, then buy and sell, then each configured size.
Only hold is available on gaps and after the option cutoff. Request masks
only during an active episode.

`reset(run_id)`:

- loads that run
- starts flat: no positions, cash = 0, NLV = 0
- skips ticks until the first usable tick, with no trading on the skipped ticks
- returns the state of that first usable tick
- fails if the run has no usable tick

`step(action)`:

- if the current tick is unusable, ignore the action and follow the unusable-tick rules
- otherwise apply the action or reject it
- hedges RTM on a usable tick
- on tick 299, settles after the hedge
- otherwise advances one tick
- returns `next_state`, `reward`, `done`, `info`

`info` must include:

- whether the action was accepted, rejected, or skipped because the tick was unusable
- fill prices and sizes
- hedge trades
- fees
- spread costs
- the four reward parts
- `limit_usage`
- positions, cash, NLV, portfolio delta, portfolio vega
- `outside_delta_band`, `delta_fine` and terminal `settlement`

The account in `info` is after the hedge and fine at current marks, before
advancing or settling. After completion, `evaluation_log()` reports whole-book
NLV changes to the start of ticks t+3, t+15 and t+30 (missing when unavailable),
and `pnl_to_settlement` from each tick start through final settlement.

Also provide a rule-based baseline policy:

- if implied vol is above announced vol, sell that option
- if implied vol is below announced vol, buy that option
- otherwise do nothing
- the environment hedges

## Out of scope for v1

Do not add these until v1 works:

- live RIT trading
- policy-controlled RTM hedge
- deliberately opening or worsening a delta violation
- trading several options in one tick
- continuous order size
- a website

## Done when

A held-out run can be replayed from the first usable tick through settlement.
The baseline can trade in the environment.
Final P&L is printed.
Position limits hold. Any remaining delta excess is logged and charged.
The four reward parts are logged every tick.
