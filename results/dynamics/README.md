# Phase 4 · Should the bot wait before switching?

**Keep the Phase 3 strategy unchanged for review.** Early volatility convergence has momentum. Waiting for it to finish in the same option reduced profits in all eight comparisons. The replacement often remained attractive, but much of its advantage disappeared quickly.

[Study plan, definitions and reproduction](../../experiments/dynamics/README.md) · [Individual market results](diagnostics/episodes.csv) · [Full comparison](diagnostics/policy_comparison.csv)

![Convergence speed, opportunity persistence and profit comparison](findings.png)

## Does a rapid move tend to continue?

We compared similar gaps at the same time after scheduled announcements in weeks 2–4. The gap is the absolute distance between market implied volatility and announced volatility. A drop from 8 to 6 volatility points closes 2 points. Speed groups came from 336 training runs. The results below use 84 validation runs.

| Previous three ticks, slowest to fastest within each group | Chance of closing more gap over the next three ticks | Mean points closed |
|---|---:|---:|
| Bottom quarter, often widening | 50.5% | 0.06 |
| Second | 59.7% | 0.47 |
| Third | 64.9% | 0.64 |
| Top quarter | 78.7% | 1.32 |

At ages 4–14 the fast group closed **1.26 more points** than the slow group (95% interval 0.94 to 1.58). With a tick separating measurement windows, the difference was 1.41 points. Later in the week the apparent reversal largely disappeared with that separation (0.01, interval −0.04 to 0.07). A shared noisy price can create a misleading reversal. [Momentum table](diagnostics/momentum.csv)

A smooth slow–fast–slow pattern was rare under a strict check. Only 12 of 252 weeks had five consecutive shrinking three-tick blocks with speeds rising to one interior peak and then falling. The fastest block was the first in 87 weeks. The average gap closed fell from 1.53 points over ticks 1–4 to 0.42 over ticks 13–16. This neither rules out noisy individual S curves nor establishes a universal curve. [Block averages](diagnostics/trajectory.csv) · [Peak counts](diagnostics/shapes.csv)

The existing neural network already uses history. Removing seven recent movement summaries raised early forecast error from 0.615 to 0.633 points in one matched refit. The small difference is exploratory. The refit hit its 40-epoch limit and the numerical backend issued matrix-operation warnings. All evaluated predictions were finite. The refit was used only for this comparison. All financial replays used the original Phase 3 forecasts. [Forecast comparison](diagnostics/forecast_check.csv)

## What happens to the next opportunity?

Among 1,457 early switches of at least 100 same-side contracts, 953 started with net exposure that could benefit from convergence. Of those, 904 still had exposure in that direction after the switch, but only 83 retained at least 90% of the original sensitivity. The optimizer often changed the amount of exposure substantially. [Rotation counts](diagnostics/rotations.csv)

For the more specific question, we found **291 baseline switches across 74 markets** with a still-positive estimated entry edge on the outgoing option and a larger one on a same-side replacement. We checked the replacement again at later quotes. Each edge is the estimated advantage per contract after the entry spread and fee. Future prices only enter this retrospective measurement.

| Delay | Still positive | At least 80% of the initial edge remains |
|---|---:|---:|
| 1 tick | 88.3% | 27.1% |
| 3 ticks | 75.3% | 17.2% |
| 5 ticks | 73.9% | 7.9% |

For example, at tick 79 in the [first recorded pair](diagnostics/pairs.csv), the bot reduced its short RTM50C exposure and added short RTM51C. Estimated edges were $27.28 and $37.10 per contract. Three ticks later the RTM51C edge was $17.60. It remained attractive, yet waiting had given up over half the estimated advantage. Each valuation uses a fresh rolling forecast. These figures do not measure realized trade profit.

Across all early opportunities with a positive best entry edge, that option was still best in the same direction three ticks later just 15.5% of the time. [Option persistence](diagnostics/persistence.csv)

## What happened when we actually waited?

Each variant traded through settlement on the same 84 paths. Decisions used only observations available at the tick. Each portfolio evolved independently, with new optimization, hedging, fees, spreads and fines. The existing strategy averaged **$904,481**.

| Temporary rule | Mean terminal P&L | Change vs Phase 3 | Markets improved out of 84 |
|---|---:|---:|---:|
| Hold all options 1 tick | $887,668 | −$16,813 | 12 |
| Hold all 3 ticks | $873,924 | −$30,556 | 8 |
| Hold all 5 ticks | $854,448 | −$50,032 | 2 |
| Recheck all each tick for up to 5 ticks | $875,008 | −$29,473 | 4 |
| Reconsider all every eligible tick, allowing repeated delays | $845,932 | −$58,549 | 3 |
| Protect one option 1 tick | $893,396 | −$11,085 | 20 |
| Recheck that one option for up to 5 ticks | $886,457 | −$18,023 | 9 |
| Protect one only while both estimated edges qualify, reassessed every tick | $887,024 | −$17,457 | 14 |

The last rule comes closest to the proposed scenario. It left other trades available and saved $15,633 in fees and spread per market. Gross trading gains before costs and fines fell by about $33,089. The result was 14 wins, 60 losses and 10 unchanged markets. Its simultaneous 95% interval for net change was **−$23,999 to −$10,915**. Separately, mean losses were $18,863 on the original 53 and $15,052 on the additional 31.

## What we can conclude

The evidence supports early momentum and challenges the assumption that most of the replacement opportunity will still be there later. None of these waiting rules earned enough to justify changing Phase 3. The experiments do not prove that every switch was optimal or that other adaptive strategies cannot improve it.

All 756 full replays matched the independent engine within seven cents. The unchanged policy matched the archived Phase 3 results within a cent. The 78 reserved runs were excluded. Validation markets were previously used in Phase 3, so fresh data would be needed for independent confirmation. The replay assumes immediate fills without market impact. Results can change with latency or limited liquidity.

**Review stop.** No RL state space or action space has been designed. No RL training was run.
