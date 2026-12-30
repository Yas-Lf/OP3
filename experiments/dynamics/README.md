# Phase 4 · Study plan and reproduction

[Read the findings](../../results/dynamics/README.md) · [Inspect the tables](../../results/dynamics/diagnostics/)

**Review gate.** Stop after measuring market dynamics and evaluating temporary trading rules. The study leaves the bot, trading environment, RL design and Phase 3 forecaster unchanged.

## Questions and decision criteria

1. **Does convergence build and slow down?** Plot the mean absolute gap closed over non-overlapping three-tick blocks. For each week record the fastest of the first five blocks, starting at age 1 to exclude the announcement jump. Count a strict single peak only when all five blocks shrink the gap and speeds rise then fall at an interior peak. This is a descriptive shape check. Noise can hide a smooth underlying process.
2. **Does recent speed predict future convergence?** Use the 336 training markets to form speed quartiles separately at each age and one-point signed IV minus AV bin with at least ten observations. Apply the frozen cutoffs on 84 validation markets. Compare the fastest and slowest groups on absolute gap reduction and chance of shrinking in the next three ticks. Require a positive early difference both normally and when the previous window ends one tick earlier. Report ages 15–69 separately. These observational groups can still differ in other ways.
3. **Does that information help a forecast?** Refit the same Phase 3 three-tick MLP without seven explicit history summaries (IV changes over 1, 3 and 5 ticks, gap change, speed, acceleration and rolling IV standard deviation). Compare per-market mean absolute error against the full network and curve. Keep the same 40-epoch budget and seed. Other features, including the filtered curve and matured error, retain history. A single refit cannot isolate acceleration or exclude initialization effects.
4. **Does the alternative stay attractive?** Revalue the same option and side at 1, 3 and 5 ticks using the forecast available then. Count both positive edges and retention of at least 80% of initial edge. A per-contract entry edge equals signed forecast fair value minus signed midpoint, multiplied by 100, less half the dollar spread and a $1 fee. This isolates pricing. It omits future exit costs, hedging and the optimizer's RTM drift adjustment. It is neither a realized return nor a trade instruction.
5. **Do actual switches eliminate exposure?** Compare positions before and after all fills per tick. Match reductions and additions separately for longs and shorts, summing the smaller quantity on each side. A single reversal alone does not count. Require at least 100 matched contracts, one full order clip. Compute signed portfolio vega at the same pretrade marks before and after, oriented toward AV. Measure preservation of direction separately from retaining 90% of exposure.
6. **Does waiting improve terminal profit?** Compare complete paired simulations. A candidate must improve mean net P&L with a simultaneous interval above zero and agree in direction on original and additional validation markets before further investigation. These are exploratory comparisons on reused validation data. The narrower single-option and positive-pair checks were added during analysis. No model selection or deployment follows automatically.

## Replay rules

Use weeks 2–4, with age zero at ticks 75, 150 and 225. The early window is ages 4–14, allowing three ticks of post-jump history. The later comparison covers ages 15–69. Discard missing endpoints rather than substituting observations across gaps or week boundaries. Prices and forecasts after the decision appear only in diagnostics.

Run the Phase 3 policy each tick. Inspect its first proposed plan before fills. A trigger requires a material switch, a smaller absolute gap than three ticks ago without crossing AV between endpoints, a forecast closer to AV, and net removed vega aligned with convergence. Replays use the available forecast even if a subsequent observation is missing. Each rule uses its own current holdings. After a delay the optimizer recomputes from scratch. No deferred order is queued.

| Rule | Intervention |
|---|---|
| Baseline | Phase 3 unchanged, up to three plans per tick |
| Wait 1, 3 or 5 | On the first trigger each week, keep option inventory fixed for that many market ticks |
| Adaptive | Start on the same trigger, release on the first reassessment that fails the trigger test or after five ticks |
| Rolling | Recheck independently at every age 4–14, including after release |
| One option | Fix the largest outgoing aligned vega contribution for one tick or adaptively. In the latter case also release if that option is no longer being reduced on the aligned side |
| Positive pair | Recheck every age 4–14. Among aligned options with at least 100 contracts removed or added individually, require a positive outgoing entry edge and a strictly higher incoming one. Protect the largest qualifying reduction by quantity for this tick. Allow all other trades |

Adaptive windows started by age 14 may finish later. Whole-portfolio delays keep RTM hedging active. Single-option rules temporarily set that option's buy and sell bounds to zero inside each optimizer solve in the replay worker. All other instruments remain free. Original solver restored after each call. The positive-pair rule may select a different contract on the next tick. Actual baseline pair counts use net filled changes, while interventions operate on proposed changes and subsequently evolving portfolios. Overlapping observations are never added up as profits.

For every variant verify position accounting, fees, spread, fines, absence of resting and rejected orders, and terminal agreement with the independent simulator within $1. Require the baseline to match archived Phase 3 P&L and execution costs within one cent. Resample whole markets together across variants 20,000 times (seed 2026). Report percentile intervals and approximate simultaneous 95% intervals using the maximum standardized bootstrap deviation across the eight comparisons. These intervals do not correct for earlier research on the same recordings.

## Reproduce

From the project root, use the [Phase 3 setup](../../models/FORECASTING.md). On a fresh clone run the first two preparation commands below. If the original local Phase 3 artifacts are present, start at `switch_replay`. Keep assertions enabled.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python op3.py forecast_features
.venv/bin/python op3.py forecast_train
.venv/bin/python op3.py switch_replay
.venv/bin/python op3.py market_dynamics
.venv/bin/python -m pytest -q tests
```

Preparation regenerates Phase 3 tables and local models. The two study commands write only Phase 4 results and a local ignored positions cache in `models/forecasting/rotations.parquet`. No reserved-market outcomes enter these analyses. Week 1 and late ticks still count toward terminal P&L. Instant full fills, historical quotes without market impact and the fixed expert execution assumptions limit generalization to live RIT.
