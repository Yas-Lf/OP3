# Phase 3 · When to correct the expert’s volatility forecast

**Decision.** Carry the three-tick neural forecast forward as the working policy for the 14 ticks after each weekly announcement. Keep the five-tick version as a simpler control. The evidence supports using a correction in that window. It does not resolve which of the two horizons is better.

The bot keeps its original optimizer, sizing, hedge decisions and execution logic. It changes the expert forecast horizon from five ticks to three throughout each run. It adds the full neural correction only on ticks **76–89, 151–164 and 226–239**. The network has no role on ticks 75, 150 and 225 themselves. Three ticks refers to forecasting, not a minimum holding period.

## Financial results

Mean net P&L rose by **$41,355 per simulation (4.79%)**. The median paired gain was $36,270. The model outperformed the original expert in 72 markets and underperformed it in 12. Its largest shortfall was $32,387.

| Validation cohort | Expert | Three-tick ML | Mean paired gain | 95% paired interval | Wins |
|---|---:|---:|---:|---:|---:|
| All 84 | $863,126 | $904,481 | $41,355 | $33,107–$49,818 | 72/84 |
| Original 53 | $800,746 | $840,092 | $39,346 | $29,217–$49,667 | 45/53 |
| Additional 31 | $969,775 | $1,014,565 | $44,789 | $31,096–$59,715 | 27/31 |

The 53 and 31 are parts of the same 84-market validation set. Amounts are rounded independently. The 95% simultaneous interval against the expert across the fixed menu of 30 alternatives is **$28,996–$53,714** for the selected policy. These estimates resample markets with fixed fitted models. They do not cover a new training seed, prior exploratory decisions, a different simulator or a change in live execution.

![Paired gain by intervention and across individual markets](paired_gains.png)

### What generated the gain?

1. Changing the expert curve alone from five to three ticks raised mean P&L by $3,252. The paired interval of −$2,690 to $9,524 includes zero.
2. Keeping that three-tick horizon fixed and adding the neural correction raised P&L by another **$38,103**. It won 74/84 comparisons with a paired interval of $30,745–$45,619.
3. The three-tick neural policy beat five-tick neural correction by only $1,694 on average and won 40/84 comparisons. Their paired interval spans −$5,185 to $8,646. The five-tick version needs fewer changes to the original strategy and traded less.

| Validation metric | Original expert | Three-tick neural | Five-tick neural | Five-tick specialist trees |
|---|---:|---:|---:|---:|
| Mean net P&L | $863,126 | $904,481 | $902,787 | $901,908 |
| Median net P&L | $806,448 | $844,486 | $850,398 | $847,298 |
| 10th percentile | $467,534 | $503,429 | $500,716 | $506,669 |
| Worst market | $164,904 | $175,648 | $159,885 | $165,998 |
| P&L standard deviation | $355,784 | $360,767 | $359,112 | $356,798 |
| Mean maximum drawdown | $42,807 | $43,370 | $42,559 | $42,296 |
| Largest maximum drawdown | $86,635 | $86,672 | $86,635 | $86,635 |
| Mean delta fines | $2,761 | $2,709 | $2,916 | $2,849 |
| Mean fees and spread | $631,048 | $649,363 | $631,994 | $630,087 |
| Mean contracts traded | 311,794 | 321,045 | 312,276 | 311,302 |

All three ML columns apply full corrections only on the 14 ticks after each announcement. The neural candidate improved the lower tail of final P&L, though its typical intraday drawdown increased slightly. The execution assumptions matter given the high turnover. The three-tick candidate traded about 9,251 more contracts per simulation. Even small differences in fill quality could change the ordering of these policies.

## Why intervene after the announcement?

The original expert earns 42.3% of marked P&L in week 1, 30.8% in the 14 post-announcement ticks across weeks 2–4 and 26.8% during later regular trading. The three announcement ticks together contributed only $215 in mean marked P&L. Blocking option trades on those ticks cost $7,442 per run. Blocking the entire first 15 ticks cost $246,368, while blocking only regular-period trading cost $216,785. These separate counterfactuals include subsequent portfolio changes and cannot be added together.

![Forecast errors by market period](forecast_accuracy.png)

Three-tick mean absolute error fell from 0.688 to 0.531 volatility points overall. Error on the announcement itself rose from 6.66 to 6.92 points. Applying the neural correction only at those three ticks lost $12,171 versus the three-tick curve. Error in the next five ticks fell from 1.33 to 0.67 points, then from 1.27 to 0.62 in ticks +6 to +14. Regular trading error also fell, but correcting only that window lost $74 versus the three-tick curve. Forecast accuracy alone would have given a misleading signal about where to trade.

### How much of the opportunity did the model capture?

The matched three-tick curve averaged $866,378. Substituting actual future common IV only in the same 14-tick windows raised it to $904,723. ML captured $38,103 of this $38,345 difference, or **99.4% of that particular replay gain**. Giving the optimizer future IV throughout all eligible ticks instead yielded $1,006,769. Relative to that broader $140,391 gain, the selected correction captured about 27%. These comparisons do not imply 99% forecasting accuracy.

The five-tick neural correction even earned $1,389 more than the corresponding narrow oracle. A perfect IV input alone cannot optimize the sequence of trades. The planner still uses current spot and time to expiry, pays costs and changes future holdings. Oracle ratios can exceed 100%. Oracle inputs deliberately use future quotes and are excluded from model fitting, screening and policy execution.

## Audit and limits

- 336 training simulations, including a 67-market internal screen. The 84 validation simulations supplied no fit rows. The 78 reserved simulations were excluded from Phase 3 evaluation. Earlier expert research reportedly examined those markets. Independent future runs remain the cleanest confirmation.
- Checked news timing for 124,487 rows, exact label timestamps and matured errors. Truncated each of 84 validation tapes at a rotating cutoff and removed future news. Earlier features and predictions matched. Missing future prices did not suppress otherwise eligible decisions.
- Refit all 15 family/horizon combinations on training data alone. They reproduced saved validation predictions within tolerance. Neural fits reached the 40-epoch limit. Local numerical libraries emitted matrix multiplication warnings during fitting. Outputs were finite and the neural and Ridge forecasts also matched an independent forward calculation. This does not establish convergence.
- The financial pass replayed 31 configurations on each market, matched the prior 2,604 episode P&Ls within one cent and reconciled each tick to position moves, spreads, commissions and fines. The two accounting engines agreed within $0.09 on each episode. A zero correction reproduced the original five-tick baseline. The 504 oracle replays were separate.
- This remains historical validation with immediate full fills, up to three plans per tick, no simulated liquidity depletion and no order latency. The models were selected after prior research on these validation markets. No live RIT result or independent replication is claimed.

**Recommendation for the next phase.** Freeze the expert and both post-announcement neural variants as controls. Test whether an RL policy improves net P&L after costs over the fixed strategy, especially where the first market reaction is still hard to predict. Measure the extra trades and drawdown incurred. No RL fine-tuning was performed in Phase 3.

## Evidence

[Settings, feature dictionary and reproduction](../../models/FORECASTING.md) · [Audit and software versions](diagnostics/audit.json)

[Period attribution](diagnostics/periods.csv) · [Original 53](diagnostics/periods_original53.csv) · [Trading restrictions](diagnostics/counterfactuals.csv) · [Coverage](diagnostics/coverage.csv) · [Screening](diagnostics/screening.json) · [Forecast accuracy](diagnostics/forecast_errors.csv)

[Integration menu](diagnostics/integration.csv) · [Financial results](diagnostics/profitability.csv) · [Leader comparisons](diagnostics/leader_pairs.csv) · [Per-market results](diagnostics/episodes.csv) · [Foresight diagnostics](diagnostics/oracle_diagnostics.csv)
