# Phase 3 · Preliminary execution and feature comparison

**28 December 2026 · 12 trained policies · 53 shared validation markets**

Which changes warrant further training? C had the highest average terminal P&L and was the only arm profitable on average for each seed. The financial inputs helped under V1 execution. Under V2 execution the combined configurations lagged their corresponding execution-only arms on average. Two seeds at a short horizon cannot establish the long-run ranking.

## Terminal dollars per validation episode

| Arm | Execution | Financial inputs | Delta mask | Seed 42 | Seed 43 | Mean | Mean fines | Mean fees and spreads |
|---|---|---|---|---:|---:|---:|---:|---:|
| A | V1 | Off | On | −56,453 | 31,067 | −12,693 | 58,099 | 17,394 |
| B1 | V2 | Off | On | 45,951 | −32,568 | 6,691 | 28,323 | 45,561 |
| B2 | V2 | Off | Off | −130,283 | −95,004 | −112,643 | 74,403 | 117,859 |
| C | V1 | On | On | 13,442 | 39,670 | 26,556 | 53,287 | 19,192 |
| D1 | V2 | On | On | −40,817 | −63,956 | −52,386 | 23,948 | 76,006 |
| D2 | V2 | On | Off | −168,685 | −107,961 | −138,323 | 109,788 | 102,012 |

P&L already includes fines and execution costs. C beat A on 41 of 53 matched markets for seed 42 and 28 for seed 43. The mean advantage was $69,895 and $8,602 respectively. B1 beat B2 on 49 and 39 markets. D1 beat D2 on 43 and 33. These are repeated comparisons on the same markets.

## Diagnostic findings

- **Order budget.** Across the eight V2 policies, 88.7–99.1% of ticks with at least one option fill exhausted the ten-order allowance. Some policies frequently skipped trading altogether. In B1, the mean active share was 39.7%. Exhausting the budget can result from one large request or repeated small ones.
- **Cost of execution.** B2 averaged $119,335 less than B1. Of that gap, $46,079 came from higher fines and $72,298 from higher fees and spreads. The remainder before both expenses was about $957. This accounting comparison alone cannot explain why the policies traded differently.
- **Next experiment.** Keep A and C as matched references. Before extending every V2 arm, log same-tick reversals and voluntary finishes, then compare smaller order budgets with ten under identical seeds and delta rules. Avoid penalizing overall trading frequency based on this pilot.

## Protocol and files

Each model trained from scratch with γ = 1, GAE λ = 0.93, two 128-unit hidden layers and eight simulator instances. The first full PPO rollout past 25,000 market ticks ended at 28,672 ticks for A and C and 25,070–25,571 for V2. V2 used 172,032–184,320 decisions. The two execution modes differ in both market exposure and optimization updates. Recorded training time includes setup and saving/reloading under concurrent CPU load, excluding validation. No direct comparison to the 1M V1 results is warranted.

The runner verified the Phase 1 fingerprint and split. Each saved policy ran deterministically on the same 53 validation paths with settlement reconciliation. The 51 reserved test paths and expanded recordings were excluded from training and evaluation.

- [Comparison](comparison.csv) averages the two [seed-level summaries](runs.csv). P10 and medians are averages of within-seed statistics. Profitable counts are averaged per 53 markets.
- [Validation](validation.csv) contains all 636 episode records. Orders are option child fills, requests are aggregate trades, and decisions include explicit finishes. Quantity averages divide total absolute contracts by requests or orders within a seed. Percentages use all replay ticks except full_when_active_pct, which uses ticks with fills.
- [Execution assumptions and reproduction](../../models/V2.md) · [Aggregation script](../../experiments/v2/preliminary.py)
