# Phase 3 · Supervised volatility forecasts

[Results and decision](../results/forecasting/report.md) · [Feature list and screening choices](../results/forecasting/diagnostics/screening.json) · [Code](../experiments/forecasting/)

## Candidate to carry forward

Use the original v3 optimizer with a **three-tick curve across the episode**. On ticks 76–89, 151–164 and 226–239 only, correct that curve with the three-tick unified neural network. Use the original curve if there is no current reliable common IV or the full horizon would cross a week or reach settlement. The three actual announcement ticks retain the bot's boundary rule. Unchanged current strike IVs drive delta estimates. The five-tick network on the same windows is the close alternative.

These are offline policies. The replay precomputes causal signals for efficiency. A deployable implementation would keep the expert and feature histories in sync each tick, including outside the intervention windows. Replay lookups must never be used as live inputs. No RL model is trained here.

## Reproduce from the repository root

Python and package versions, file fingerprints and audit counts are in [audit.json](../results/forecasting/diagnostics/audit.json). Install the ML dependencies from the repository root. The [bot, engine and packed recordings](../algorithm/) are bundled. Only load trusted local joblib files. The learner uses the expanded recordings. The original Phase 1 manifest determines membership of the smaller comparison cohort.

```sh
.venv/bin/python -m pip install -r requirements-ml.txt pytest
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python op3.py profit_periods
.venv/bin/python op3.py forecast_features
.venv/bin/python op3.py forecast_train
.venv/bin/python op3.py forecast_replay
.venv/bin/python op3.py forecast_finance
.venv/bin/python op3.py forecast_audit
.venv/bin/python op3.py forecast_report
.venv/bin/python -m pytest -q
```

Run without Python optimization so assertions remain active. The commands replace their own outputs in `results/forecasting/` and Git-ignored `models/forecasting/`. Archive both before changing a protocol. The last reporting command can regenerate the charts and summary tables directly from the committed episode, oracle, forecast error and split files without loading models or the bot. Phase 3E cross-checks the original 53 markets against the earlier benchmark and horizon files. If missing, regenerate those with `benchmark_v3` and `forecast_oracle` first.

## Sources and splits

The expanded tape contains 498 usable simulation IDs. The existing ID hash buckets allocate 336 to training, 84 to validation and 78 to reserve. Simulation IDs are never predictors. The model selection sample comprises 67 of the sorted training IDs, drawn without replacement using NumPy seed 42. The other 269 fit screening models. Final fits use all 336. Validation includes the original 53 and 31 additional markets. They are disjoint subsets of the 84. No test trajectories were used for Phase 3 fitting, selection or evaluation. The external expert author previously reported forecast diagnostics on the combined validation and test cohorts. New independent runs are preferable for final confirmation.

## Feature dictionary

IV and AV are decimal annualized volatilities. IV is the mean of the expert's finite strike estimates, obtained from contemporaneous option and RTM quote midpoints. AV is the announced volatility visible to the expert. News must be live, present in the recorded news count and past both the timestamp and first-seen checks. One feature row is built per eligible tick. All 33 fields below are recomputed separately by run.

| Fields | Definition |
|---|---|
| iv, av, gap, abs_gap | Common IV, current AV, IV minus AV and its magnitude |
| previous_av, change_av | Prior weekly AV and current minus prior AV |
| initial_gap | First observed gap in the current week |
| week, elapsed, to_news, remaining | Week 1–4, tick modulo 75, time to next scheduled weekly boundary if any, 299 minus current tick |
| prior_mid, prior_width, surprise | Previous forecast range midpoint and width for this week, and current AV minus that midpoint |
| spot, spread, dispersion, reliable | RTM midpoint, mean option spread, population SD of finite strike IVs, and number of such strikes |
| announcement | Indicator for ticks 75, 150, 225 |
| curve, expected | Expert forecast for the selected horizon and forecast minus current IV |
| iv_change1/3/5, spot_change1/3/5 | Current minus value exactly 1, 3 or 5 ticks earlier |
| gap_change, speed, acceleration | One-tick gap change, three-tick gap change divided by three, second IV difference |
| iv_std, realized | Five-observation sample SD of IV and of RTM log returns, both ending now |
| matured_error | Current IV minus the forecast made h ticks ago for this tick, within the week only |

Gaps in the tape remain missing. Lags and windows follow exact market time. The first weekly observations can use observed price history from the prior week. Forecast targets and matured forecast errors never span weeks. Future quote availability controls whether a label can be scored, never whether the replay can take an action.

## Fitting and screening

For each h in 1, 3 and 5, fit 100 × (IV at t+h minus expert forecast at t). Convert the prediction back to decimal units, add it to the expert forecast and floor the resulting IV at 3%. The optimizer receives the curve plus alpha times this correction. No future RTM price, option price or hedge target enters that optimization. Alpha is 0, 0.5 or 1. Prediction metrics are in volatility percentage points, with signed bias defined as prediction minus outcome. Directional accuracy compares signs of changes from current IV, counting exact ties as a third category.

| Family | Settings |
|---|---|
| Ridge | Median imputation, standardization, L2 coefficient 20 |
| Histogram gradient boosting | 100 iterations, 15 leaves, minimum 20 observations per leaf, learning rate 0.07, L2 coefficient 2, no early stopping |
| Neural network | Median imputation, standardization, 32 and 16 ReLU units, Adam, batch 256, L2 coefficient 0.01, 40 epochs |

Stochastic models use seed 42. Preprocessing fits training rows only. Also fit specialized Ridge and boosted trees separately for the three announcement ticks, following 14 ticks, and remaining ticks including week 1. Each model family is ranked by the equally weighted average MAE of five periods on the inner 67. The unified MLP ranked first at each horizon and the trees led the specialized variants. The networks reached the epoch cap. No convergence guarantee is implied.

The fixed replay menu includes three curves, the MLP at all three horizons and specialized trees at five ticks. Each ML variant has five full-strength windows and two half-strength blends. The windows are announcement only, following 14, both combined, regular trading in weeks 2–4, or all eligible ticks. Half strength applies to the combined and all-tick windows.

## Measurement

- [3A](../results/forecasting/diagnostics/periods.csv) attributes the change from the start of t to the start of t+1 to t. Settlement has its own row. Costs include actual fees and spread paid relative to midpoint. Gross positions, absolute delta and absolute vega are tick averages. Drawdown in 3A starts fresh in each contiguous segment. In each counterfactual the portfolio evolves independently, with fixed option holdings and the expert's stock objective optimized during blocked periods.
- [3F](../results/forecasting/diagnostics/profitability.csv) uses dollar settlement P&L after costs and fines, sample SD across simulations, and peak-to-trough NLV from zero through settlement at tick resolution. Both the average of episode maxima and the largest episode maximum are shown. It does not measure transient intratick drawdown. Dollar costs are already included in P&L.
- Paired deltas subtract the original five-tick expert in the same market. The separate same-horizon column isolates the forecast correction. In [leader pairs](../results/forecasting/diagnostics/leader_pairs.csv) the sign is the selected three-tick candidate minus the listed alternative. Wins require more than one cent of improvement.
- Pointwise 95% intervals use 20,000 percentile bootstrap resamples of whole markets, seed 2026, mirrored across strategies. For each cohort, simultaneous bands use the 95th percentile of the maximum absolute centered bootstrap mean divided by the observed standard error across the 30 nonreference contrasts. This addresses the fixed menu, not prior exploratory decisions or fitting uncertainty.
- [Oracle values](../results/forecasting/diagnostics/oracle_diagnostics.csv) are intentionally noncausal. They use the same eligible current and future common IVs, clock, horizon and intervention windows as the matched policy. Missing future observations revert to the curve. The opportunity ratio divides the mean same-horizon gain by the corresponding oracle gain, only for positive denominators. Earlier oracle work shortened horizons near boundaries. These diagnostics require the full horizon. The ratio is not a ceiling.
