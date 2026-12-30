# Phase 4D–G study protocol

[Results and decision](../../results/controls/README.md) · [Per-market tables](../../results/controls/diagnostics/) · [Earlier switching study](../dynamics/README.md)

## Comparison design

- The 336 training markets are split by the same seed and membership used for Phase 3 screening. Fit the three Phase 3 MLPs on 269 runs and forecast the remaining 67. Rank fixed settings (including the reference) and simple adaptive rules separately by mean terminal P&L on those 67. Keep the two winners unchanged for the stress comparison. No combinations of winning parameters are optimized.
- For validation use the frozen Phase 3 forecast tapes from the models fitted on all 336 training markets. Reprice options at the common forecast using current spot and time. Use the expert curve outside ages 1–14 of weeks 2–4 and whenever the correction is unavailable. The one-, three- and five-tick policies use their respective curves and corrections. The weekly announcement itself keeps the expert's boundary rule.
- Use identical 84 validation markets and replay through settlement, including costs and fines. The 53 original and 31 additional markets are subsets. The 78 reserved markets do not enter the comparisons. The 84 have supported earlier research, so this is exploratory evidence. Validation-wide comparisons of all candidates describe sensitivities. Only the training winners count as selected.
- Market inputs come from the bundled simulator and news available at the current tick, including the recorded news count. The forecast table contains no targets. The portfolio cannot affect the recorded market. Each strategy receives its own actual inventory on every replan. Reuse optimizer output only within the same market for exactly matching tick, positions, shares and settings. Simulate up to three plans per tick. Preserve V3 batch splitting, stock hedges, expiry, exchange limits, order clips and fines. The isolated strategy module applies research settings locally.
- Check baseline P&L and costs against the existing three forecast horizons. Also require clean execution and two switching controls to match archived terminal P&L within $1 and identical option volume and hold counts. Finite-precision delta differences between the two replay engines can produce cent-level fine differences. Net profit, including settlement, is the primary outcome. Drawdown is measured from initial zero at tick boundaries through settlement. Stock movement is the mark change on the share position alone and does not isolate hedge quality.

## 4D · Exposure

Base gross limit is 2,500 contracts, net limit ±1,000. The fixed 50% and 75% limits start at tick zero. Adaptive limits apply 1,875 or current gross, whichever is higher, reassessed at the start of each decision tick and held over intratick replans. They limit expansion and can still permit shifts between options. The forced reservation variant alone sets a new cap below existing gross.

| Rule | Restrict when |
|---|---|
| reserve / reserve_force | Five ticks before scheduled announcements at 75, 150 and 225 |
| confidence | The three-tick reference forecast made three ticks ago missed current IV by over one volatility point within the same week. No restriction if unavailable |
| opportunity | The best absolute valuation gap net of immediate spread and fee is below $5 per contract |
| risk | Absolute net portfolio vega exceeds $4,000 per volatility point at current strike IVs |

Record post-fill gross and net saturation. Separately record the fraction of decision ticks with a positive marginal value above 1e−7 in the **first** linear program for additional gross or net capacity. This is a local estimate in the optimizer's continuous objective. It does not imply that a restricted trade would actually have been profitable. Count how many end-of-tick option inventories differ from the reference along each whole trajectory.

## 4E · Optimizer

| Parameter | Fixed variants | Adaptive diagnostic |
|---|---|---|
| Estimated fraction of exit costs | 0, 25 (base), 50, 75, 100% | 0% early, 50% otherwise |
| Internal hedge band in shares | 0, 2,000, 4,000, 6,000 (base), 7,000 | 2,000 early or above the vega threshold, 6,000 otherwise |
| Forecast horizon | 1, 3 (base), 5 ticks | 1 at ages 1–5 after news, 3 at 6–14, 5 otherwise |
| Scale on expected option mispricing | 0.75, 1 (base), 1.25 | 0.75 after a large matured error as above, otherwise 1.25 early and 1 elsewhere |
| Estimated RTM mean reversion | Reference coefficient 0.1 or disabled | None |

Early means ages 1–14 after weeks 2–4 announcements. The actual delta fine threshold stays at 7,000 shares. A zero target is subject to stock constraints, integer sizing and the optimizer's soft penalty. The expert always uses full estimated exit costs at the final two trading ticks. Changing the valuation scale leaves actual fills, fees and the delta inputs unchanged for any given order. Disabling the drift term removes both option and stock contributions in the objective.

## 4F · Execution stress

The simulator has recorded quotes without depth, impact or observed order latency. These are sensitivity scenarios, not estimated live probabilities. A batch is one wave in the expert planner, potentially containing many orders.

- **Individual effects.** With seeds 41, 42 and 43, independently compare 10% of option orders filling at half size (round down, minimum one), 5% missed entirely, or 5% arriving a tick late. The first trial used seed 41. The small positive partial-fill result motivated the two extra seeds. Separately cap execution at one or three batches per market tick across replans. Replanning can replace missed quantities. A delayed order keeps its original limit, attempts once before the next fresh plan and expires on a missing quote, noncrossing price or closed market. The exchange can reject orders as holdings change.
- **Price sensitivity.** Charge $0, $0.25, $0.50, $1 or $2 per contract on actual clean volume. This analytic surcharge is exact for unchanged decisions and fills because the planner consumes no cash balance. Larger surcharges can exceed a real limit order's price tolerance.
- **Combined.** Apply the three disjoint random shocks together, three batches per tick and $0.25 extra per executed option contract. Draws are indexed by seed, market, tick and option order ordinal. Corresponding order slots share randomness across alternatives, though the instruments can differ. Stock orders themselves have no random shock. In the original rule, the stock hedge from the plan still goes through even when options miss.
- **Repair.** Repeat the combined scenario. After a disrupted or budget-exhausted plan, use the actual inventory to allow additional corrective stock orders under the reference 6,000-share hedge rule. Charge all spreads, fees and fines. The corrective stock-only orders are outside the option batch budget. This is an optimistic test of access to additional hedge execution.
- For both combined variants run seeds 41, 42 and 43. Recheck Phase 3, waiting one tick, protecting one option while both edges qualify, and each distinct training winner. Reuse the [switching study definitions](../dynamics/README.md). Average seeds within each market before paired comparisons.

## 4G · Inference and hindsight

Compare candidate minus reference within each market. Report mean, median, wins above one cent, downside and paired bootstrap intervals. Resample 84 complete markets 20,000 times with seed 2026. Simultaneous 95% intervals use the maximum absolute standardized centered deviation separately for the optimizer and execution families. Training-winner contrasts and hindsight are descriptive paired comparisons. These intervals condition on fitted forecasts and the tested shock draws. They cannot account for previous research on these markets.

For each validation market the hindsight diagnostic chooses the best fixed configuration (or best tested rule) **for the complete run** with knowledge of the final results. It never splices favorable tick outcomes from incompatible portfolios. This amounts to perfect selection at tick zero within a finite menu. It is neither tradable nor a ceiling for sequential strategies.

## Reproduce from the repository root

Use the [Phase 3 dependencies](../../models/FORECASTING.md) and keep Python assertions enabled. On a fresh checkout first regenerate the local Phase 3 feature tables and forecasts with `op3.py forecast_features` and `op3.py forecast_train`. Skip those two if the matching local artifacts are already available.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python op3.py control_study --prepare
.venv/bin/python op3.py execution_stress
.venv/bin/python op3.py control_report
.venv/bin/python -m pytest -q tests
```

The first command overwrites the ignored forecast cache and two study tables. The second writes reference and challenger runs. Both support `--workers`. The reference stage can run independently using `--stage reference`. Run `--stage leaders` after the full training screen. The report command uses the exported CSVs and repository data without any model files. No RL training or specification is part of this study.
