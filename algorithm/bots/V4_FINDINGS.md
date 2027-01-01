# v4 against v3

v4 keeps v3's optimizer and order sending. It replaces the volatility forecast, and values a position a little differently.

| Mean P&L per run, `op3sim`, immediate fills | Runs | v3 | v4 | Paired gain | Better in |
|---|---|---|---|---|---|
| Training | 336 | $886,909 | $1,010,670 | +$123,761 | |
| Validation | 84 | $864,136 | $994,575 | +$130,439 (standard error 10,025) | 95% of runs |
| Both | 420 | $882,354 | $1,007,451 | +$125,097 | |

The research brief gives about $904,481 for Phase 3 on the same 84 validation runs. Its code is not in this repository,
so it was not rerun. The 78 reserved runs were not played or analysed.

`v4_validation.csv` holds the paired result of every validation run. To reproduce it:

```bash
python bots/backtest.py ../experiments/expert/op3_bot_v3.py bots/op3_bot_v4.py --split validation
```

## What changed

**The market follows a formula.** At tick t of a week with announced vol `new`, after a week with `old`:

`implied vol = new + fade x [blend x (1 + shock + jitter + bump) - new]`

| Part | Value |
|---|---|
| fade | 1 - t / end, then 0. `end` is random, about 33 to 76 |
| blend | straight line from old to new over 15 ticks |
| shock | +30% or -30%, visible on the first priced tick of the week |
| jitter | uniform within 10%, new for each strike and tick |
| bump | one strike moves 15% and returns in 10 ticks; about 1.5% chance per strike and tick |

v3 did not know the blend, so early in weeks 2 to 4 its forecast 10 ticks ahead was off by 4 to 5 vol points. A
forecast that knows the blend and the shock is off by about 0.5. v4 updates the chances of each `end` and each bump
with Bayes' rule at every tick.

**Where the gain comes from** (training runs, fast copy of the simulator, steps added one after the other):

| Step | Mean P&L | Change |
|---|---|---|
| v3 | 894,273 | |
| New forecast, v3 value rule (vol 5 ticks ahead) | 957,005 | +62,732 |
| Value averaged over the next ticks, weights 0.6, 0.24, 0.10 ... | 1,005,557 | +48,552 |
| Trade at ticks 75, 150 and 225 instead of waiting for the jump | 1,017,620 | +12,063 |
| Exit share 0.20, and no exit cost for positions held to settlement | 1,018,347 | +727 |

The fast copy sends all trades of a tick at once. The real order batches cost v4 about 8,000 per run.

## Answers to the brief

- **Optimizer: keep the linear program.** It maximizes the expected value of the portfolio after costs, which is what wins.
  What it was missing was a good value for each position. Making trades look cheaper or dearer than they are never
  helped once the forecast was right.
- **Forecast: worth changing**, and better predictions do become profit. Knowing the level of vol perfectly, future
  included, added only about 13,000 to an earlier version, so little is left there.
- **Switching positions.** Paying the full cost of both trades is the right test. The jitter is new at every tick, so
  waiting gains nothing. A bump is different: it lasts, and v4 now tells the two apart.
- **RTM pattern.** Beyond 48 and 52 RTM tends to come back, by 1 to 7 cents per tick. v3 already uses it. It is worth about
  11,000 to 14,000 per run, and the delta band prevents more.
- **Reinforcement learning.** Not tried. The rules above are simple enough to use directly.

## Tried without success

| Idea | Result, per training run |
|---|---|
| Dynamic program for the future value of holding each strike | -6,000 to 0 |
| Taking next week's position before the week ends | -2,000 to -49,000 |
| Different settings for each part of the week | about +500, not kept |
| Average of past strike noise as an extra signal | -2,500 or worse |
| Delta limit of 6,500 or 6,900 instead of 6,000 | below +1,000, with more risk of fines |

## Limits

- P&L depends mostly on the announced vols (correlation 0.86 on validation). A run averages about 680,000 in the calmest
  quarter of validation runs and 1,407,000 in the most volatile one, so any small set of runs can average well below or above 1M.
- Validation was looked at four times while building v4, twice with two or three settings side by side.
  Every setting was chosen on training runs, but validation is no longer fully unseen. The 78 reserved runs still are.
- Fills are immediate, in full, and do not move prices. v4 trades about 11% more than v3, so slow or partial fills
  would cost it more.
- The formula comes from these recordings. If the RIT case is set up differently, the constants at the top of the bot
  must be measured again.
