# What is better volatility forecasting worth?

**Diagnostic only.** The oracle deliberately uses future quotes to estimate future common implied volatility (IV). Its P&L is neither a tradable result nor a bound on what another strategy can earn. No learning or holding-period optimization was performed.

## Paired validation P&L

| Forecast ticks | Expert curve | Future common IV | Mean gain | Markets improved |
|---:|---:|---:|---:|---:|
| 1 | $783,599 | $994,647 | $211,049 | 53/53 |
| 3 | $801,691 | $944,367 | $142,677 | 53/53 |
| 5 | $800,746 | $930,661 | $129,915 | 51/53 |
| 10 | $795,924 | $872,716 | $76,792 | 43/53 |
| 15 | $794,739 | $840,835 | $46,096 | 40/53 |
| 30 | $767,738 | $789,081 | $21,343 | 30/53 |

## Five-tick forecast interventions

| Decisions receiving future IV | Mean gain vs original | Markets improved |
|---|---:|---:|
| First 15 ticks of weeks 2–4, including announcements | $123,742 | 50/53 |
| Only ticks 75, 150 and 225 | $86,048 | 50/53 |
| Only the following 14 ticks each week | $37,998 | 42/53 |
| All other ticks outside those 15-tick windows | $2,110 | 25/53 |

Each intervention starts from a fresh account. Gains need not add because holdings change subsequent decisions. At the three boundaries the expert normally returns observed IV when available, bypassing its usual convergence forecast. Using only the current announcement there earned $801,469, a $723 mean gain with 26/53 wins. This additional control was chosen after seeing the boundary effect. The testable question is how much of the next quote adjustment is predictable using information available at the announcement.

## Protocol and limitations

Run `.venv/bin/python op3.py forecast_oracle` with the bundled expert code described in the [benchmark](../benchmark_v3/README.md). The [runner](../../experiments/expert/forecast_oracle.py) uses the same 53 validation markets with up to three plans per tick. Each five-tick baseline P&L matched the archived replay within a cent. No test markets were used.

The oracle replaces only the common volatility input to Black-Scholes. It uses the expert's own strike IV estimator on future bid/ask midpoints, averaging available strikes. It keeps current spot, time to expiry, delta inputs, normal model updates, optimizer and immediate execution assumptions. Targets stop at the last tick of the current week. When a target is unavailable, is not in the future or is settlement tick 299, the original forecast remains. The horizon specifies a valuation input, never a required holding period. One-tick foresight can exploit unpredictable quote noise. Future IV is measured from quotes and need not equal a latent true volatility.

[Summary](comparison.csv) · [Paired episodes](markets.csv) · [Full-horizon absolute errors in volatility points by market and period](errors.csv) · [Announcement-only control](announced_control.csv)
