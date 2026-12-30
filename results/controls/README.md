# Phase 4D–G · Can we improve on the optimizer?

**Keep Phase 3 as the reference.** No sizing or optimizer rule delivered a reliable increase over its $904,481 average. The clearest improvement arose when execution was disrupted. Recalculating the stock hedge from actual fills recovered **$28,182** on average under combined synthetic shocks. That comparison is against the disrupted strategy, which still earned substantially less than Phase 3 with immediate fills.

[Protocol and reproduction](../../experiments/controls/README.md) · [All settings](diagnostics/optimizer.csv) · [Execution results](diagnostics/execution_summary.csv) · [Hindsight comparison](diagnostics/selection.csv)

![Optimizer and execution effects](comparisons.png)

## 4D · How much capacity does the strategy need?

The expert averaged 2,350 contracts of gross inventory. It reached the 2,500 gross limit on **78.3%** of eligible decision ticks and the ±1,000 net limit on **80.0%**. These can happen together. The initial optimizer solve valued extra gross capacity on 75.0% of ticks and extra net capacity on 74.3%. Those are estimates from the optimizer, not profits available by breaking competition rules.

| Capacity rule | Mean change vs Phase 3 | Markets improved out of 84 |
|---|---:|---:|
| Limit gross to 50% | −$354,999 | 0 |
| Limit gross to 75% | −$183,366 | 0 |
| Reserve space before news by limiting growth | −$976 | 31 |
| Force the smaller limit before news | −$4,542 | 28 |
| Limit growth after a large forecast miss | +$19 | 21 |
| Limit growth on small opportunities | −$8,614 | 21 |
| Limit growth when volatility exposure is high | −$7,799 | 16 |

Smaller books did reduce average peak-to-trough losses during a run. Halving the limit brought that measure down from $43,370 to $33,142. It also lost profit on every validation market. This study prioritizes terminal P&L. It does not establish that every individual order should be as large as possible.

## 4E · Which mathematical assumptions matter?

Changes below are average net dollars per validation run. Each comparison changes one setting or applies one predefined rule while keeping the rest of Phase 3 intact.

| Control | Fixed alternatives | Adaptive comparison |
|---|---|---:|
| Estimated exit costs, currently 25% | 0% −$4,028 · 50% −$4,161 · 75% −$22,058 · 100% −$44,318 | −$3,835 |
| Internal delta band, currently ±6,000 | 0 −$16,875 · 2,000 −$9,400 · 4,000 −$3,566 · 7,000 −$119 | −$4,266 |
| Forecast, currently three ticks | One tick −$13,294 · Five ticks −$1,694 | −$4,079 |
| Estimated pricing advantage, currently 100% | 75% −$14,332 · 125% −$13,877 | +$77 |
| RTM mean reversion | Disabled −$8,456 | — |

The 7,000 band reduced hedge expenses slightly but raised fines from $2,709 to $5,311. Targeting zero cut fines to $794 while increasing hedge expenses from $7,273 to $11,460. Other components of the book changed as well. Five ticks beat three on 44 of 84 paths despite its lower mean. None of the 24 changes had a positive lower bound in the simultaneous 95% intervals.

## 4G · Is there evidence for a useful adaptive rule?

We refit forecasts on 269 training markets and ranked strategies on the other 67. The original Phase 3 strategy won among 16 fixed choices. Among nine adaptive rules, the winner limited additional exposure when the latest fully observable three-tick forecast error exceeded one volatility point. It lagged by $264 on the screen.

| Selection method | Validation mean | Gain vs best training-selected fixed rule |
|---|---:|---:|
| Selected fixed rule | $904,481 | — |
| Selected adaptive rule | $904,500 | +$19 |
| Best fixed setting for each market, selected after settlement | $944,847 | +$40,366 |
| Best of all 25 rules for each market, selected after settlement | $947,570 | +$43,090 |

The selected adaptive rule's paired 95% interval runs from −$140 to +$173. It also trailed the stressed baseline by $3,001 without corrective hedges and $5,077 with them. The small gain under clean fills offers little evidence of improvement. The stronger-looking +$77 from adjusting pricing advantages was observed on validation and has a simultaneous interval from −$6,972 to +$7,126.

**Hindsight is a diagnostic.** It selects one entire trading path per market with knowledge of the ending P&L. It shows that the winning rule varies, but gives no evidence that the winner can be recognized in advance. The $43,090 is neither an achievable forecast nor an upper bound on RL performance.

## Research decision

Keep Phase 3 as the comparison point. The next question is whether a learned rule can improve on fixed assumptions by adjusting them during a market. The simple rules tested here do not establish whether RL can do that. Execution work is deferred.

The study covered 6,967 complete replays, including 1,675 training-screen runs, 2,100 regular validation runs and 3,192 execution comparisons. Each repeated seed uses the same underlying market. The 84 validation markets have been used before. No outcomes from the 78 reserved markets were used. Training refits hit the 40-epoch limit and the numerical backend issued warnings. Predictions were finite and the three screening error summaries matched the archived Phase 3 figures to six decimals. The validation forecasts were unchanged. The study leaves the original bot and environment intact. State and action design remain on hold pending review.

[Screening runs](diagnostics/screen.csv) · [Validation runs](diagnostics/validation.csv) · [Execution runs](diagnostics/execution.csv) · [Adaptive challenger](diagnostics/challengers.csv)

## 4F · Execution sensitivity (deferred)

A batch is a group of orders, not a single trade. A single optimizer plan can require several batches. The bot can replan up to three times per tick when there is sufficient execution capacity. The tests below limit total batches across plans.

| Scenario | Mean net profit | Mean delta fines |
|---|---:|---:|
| Immediate full fills | $904,481 | $2,709 |
| Half quantity on 10% of option orders | $906,162 | $2,789 |
| Miss 5% of option orders | $905,697 | $2,869 |
| Delay 5% of option orders by a tick | $904,761 | $2,860 |
| Up to three batches per tick | $820,866 | $17,810 |
| Up to one batch per tick | $343,177 | $154,189 |
| Combined shocks | $645,048 | $40,618 |
| Same shocks with corrective hedges | $673,230 | $4,947 |

The small partial-fill benefit persisted across three seeds (+$1,995, +$1,767 and +$1,281). Trading costs fell $3,094 on average, more than the $1,681 net gain. This suggests some marginal volume may be expensive. It does not justify deliberately missing orders. The model allows fresh plans at unchanged quotes, random misses are independent of market direction, and actual liquidity could behave differently. The isolated delay effect was inconclusive.

The combined scenario allowed three batches per tick, halved 10% of option orders, missed 5%, delayed another 5% by one tick and charged an additional $0.25 per filled contract. The random events apply to different order slots. Subsequent plans can replace missed quantities. Stock orders have no random shock. These assumptions are synthetic stress tests.

**Correcting the hedge** improved 76 of 84 markets after averaging three seeds. The simultaneous 95% interval for the mean improvement was $21,712 to $34,653. Seed-level gains were $29,504, $28,445 and $26,599. The rule saved roughly $35,671 in fines, with other changes reducing that saving to $28,182 net. The simulator allows corrective stock orders beyond the option batch limit. Whether the live bot has time for that correction is unknown.

The earlier waiting ideas remained costly. Under combined shocks, waiting one tick cost $9,227 relative to the matching stressed baseline. Protecting the outgoing option when both trades had positive estimated edges cost $7,532. With corrective hedges the respective losses were $11,048 and $9,468.

[Price sensitivity](diagnostics/slippage.csv) uses actual clean volume with decisions held fixed. Charging an extra $0.25, $0.50, $1 or $2 per option contract lowered the baseline to $824,219, $743,958, $583,435 or $262,390. Neither waiting rule overtook it at these prices.

The strongest practical question is whether live RIT can complete the intended batches and leave time for hedge correction. In a live trial, record intended and filled quantities, batch completion times, outstanding orders and residual delta before and after hedging. The offline replay has no order book depth or price impact.
