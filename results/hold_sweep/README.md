# V2 lower hold initialization

E5 led on mean validation P&L. Its hold rate fell only 1.57 percentage points from E4, and it placed more orders on active ticks. The experiment only partially addressed excessive holding.

## Deterministic validation at 100K market ticks

| Initial finish | Arm | Seed 42 | Seed 43 | Mean P&L | Hold | Orders per active tick | Mean fines |
|---|---|---:|---:|---:|---:|---:|---:|
| Default | E3 | −$84,085 | $71,056 | −$6,515 | 63.05% | 9.23 | $21,113 |
| 5% | E5 | $102,807 | $76,556 | $89,681 | 94.46% | 7.61 | $27,163 |
| 10% | E6 | $65,617 | −$41,000 | $12,309 | 88.16% | 7.87 | $66,531 |
| 15% | E7 | $71,457 | $37,448 | $54,453 | 95.98% | 6.83 | $42,008 |
| 30% | E4 | $54,142 | $68,271 | $61,206 | 96.03% | 6.20 | $18,485 |

Each seed uses the same 53 validation markets. Rates average the two policy rates. A hold means no option fill on a tradable tick. Initial finish probability is calibrated on training openings, then learned. E3 and E4 come from the [previous experiment](../hold/README.md). All arms disable delta masking and retain hedging, fines and the same-tick direction lock.

E5 beat E4 on 38 of 53 markets for seed 42 and 27 of 53 for seed 43. E5 averaged −$76,280 at 25K, $43,150 at 50K and $89,681 at 100K. E6 traded most often among the new policies, but seed 43 incurred $123,084 in average fines.

![Validation and training behavior](curves.png)

E5 held on 30% of sampled training ticks in the final interval versus 94% in deterministic validation. Compare both decision rules on identical validation markets before another sweep. Market-tick budgets were matched, but decisions and PPO updates varied. Two seeds and repeated validation reuse limit confidence. The reserved test and extra markets remain unused.

[Method](../../models/V2.md) · [Checkpoint means](comparison.csv) · [Seeds](runs.csv) · [Market outcomes](validation.csv)
