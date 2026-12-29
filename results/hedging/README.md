# Hedge replay · 28 December 2026

**Decision:** prioritize the ±5,000 buffered target for a controlled retraining comparison. Keep minimum intervention as the cost benchmark. Both saved materially on RTM turnover, with greater exposure to directional moves. The $350 difference in average profit between the alternatives is small relative to market variation.

## Protocol

The primary group comprises the ten Phase 1 checkpoints at 999,424 steps with λ 0.90 or 0.93 and seeds 42–46. We expanded from the three Phase 2 examples after seeing their initial results to check consistency across seeds. The λ 0.99 / 42 checkpoint remains in the per-policy tables as a comparator. The twelve shorter preliminary checkpoints are reported separately.

Every policy uses the same 53 validation markets, original action mask and frozen weights. No training or test-set scoring. All 23 zero-hedge replays matched their saved market-level P&L, fines and total transaction costs to within $0.00001. These are exploratory results on reused validation markets, not independent test estimates.

- **H0** uses the original nearest-to-zero whole-share hedge.
- **H1** trades only when absolute delta exceeds 7,000, then moves just inside the limit.
- **H2** uses the same trigger but trades back to 5,000 on the same side of zero.

H1 and H2 round the required adjustment up to whole shares, respecting 50,000 RTM inventory and 10,000 shares per order. When there is insufficient capacity, the residual breach still incurs a fine. The nearest-zero feasibility check remains valid because both alternatives restore compliance whenever physically possible. The hedge runs only when the market tick closes and quotes are usable.

## Leading V1 policies · responsive replay

The policy observes the portfolio produced by each hedge and can change subsequent option orders. Figures average 530 policy-market episodes per rule on 53 distinct markets. Costs include fees and spreads and are already in net P&L.

| Measure | H0 zero | H1 minimum | H2 buffered |
|---|---:|---:|---:|
| Mean final P&L | $101,976 | $111,309 | $110,959 |
| Mean RTM costs | $13,282 | $4,308 | $5,027 |
| Mean option costs | $15,505 | $15,406 | $15,502 |
| Mean fines | $9,670 | $10,028 | $10,118 |
| Mean RTM shares traded | 664,105 | 215,394 | 251,348 |
| Mean absolute residual delta | 1,252 | 4,947 | 4,243 |
| Mean maximum drawdown | $36,620 | $37,893 | $37,112 |
| Worst final P&L | −$125,191 | −$91,352 | −$95,891 |
| 10th percentile P&L | $35,792 | $39,690 | $42,034 |
| Losing episodes | 20 | 12 | 9 |
| Markets beating H0 after averaging policies | — | 43/53 | 45/53 |

All ten policies improved their mean P&L with either band. On individual markets H1 could still underperform zero by up to $15,677 and H2 by $12,993 after averaging policies. Drawdown measures the largest peak-to-trough decline from initial zero or a later peak using tick-end NLV through settlement. Residual delta is measured after hedging and before settlement, including carried exposure on gaps.

## Holding option fills fixed

The shadow portfolios replay exactly the H0 option fills, tracking differences in RTM cash flows, remaining RTM shares, marks, settlement and fines. Against the same H0 reference, H1 gained $9,205 including $8,612 lower RTM costs. H2 gained $8,212 including $7,945 lower RTM costs. Mean fines were unchanged. This isolates hedge mechanics from subsequent changes in option decisions. The worst fixed-path outcome deteriorated under both alternatives (H1 −$136,526 and H2 −$131,517). Lower turnover does not guarantee lower risk.

## Preliminary policies · responsive mean P&L across two seeds

| [Arm](../v2_preliminary/README.md) | H0 | H1 | H2 |
|---|---:|---:|---:|
| A | −$12,693 | −$12,398 | −$8,542 |
| B1 | $6,691 | $4,500 | $11,132 |
| B2 | −$112,643 | −$101,378 | −$91,139 |
| C | $26,556 | $30,264 | $29,942 |
| D1 | −$52,386 | −$42,497 | −$48,066 |
| D2 | −$138,323 | −$122,882 | −$117,588 |

H2 improved 10 of 12 checkpoints and the mean of all six arms. H1 improved 9 of 12. Band hedging alone did not recover the losses from unrestricted multi-order execution.

## Reproduction

Run `.venv/bin/python op3.py hedge_replay --workers 4` with the original local Phase 1 and preliminary checkpoints. The runner verifies the frozen cohort before scoring. [Leading V1](leading_v1.csv) aggregates the ten primary policies. [Paired markets](paired_markets.csv) shows their responsive averages. [All policies](summary.csv) and [episode data](episodes.csv) contain one H0 reference and four alternative paths per policy-market pair. Each change is relative to that pair's H0. The beats_zero field refers to outperforming H0. Drawdowns and costs are positive magnitudes.
