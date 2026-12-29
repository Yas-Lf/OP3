# E5 decision rules on the frozen validation split

Temperature 0.5 gave the highest average P&L at all three checkpoints. At 100K it spread trading across more ticks and reduced the number of orders placed together.

| Rule | 25K P&L | 50K P&L | 100K P&L | Hold at 100K | Orders per active tick | Execution costs | Delta fines |
|---|---:|---:|---:|---:|---:|---:|---:|
| Highest probability | −$76,280 | $43,150 | $89,681 | 94.46% | 7.61 | $15,317 | $27,163 |
| Temperature 0.5 | $14,282 | $45,947 | $103,535 | 72.42% | 3.55 | $29,726 | $6,269 |
| Standard sampling | −$171,429 | −$22,747 | $47,847 | 30.94% | 4.71 | $85,983 | $7,580 |

Dollar values are episode means. Behavior, combined option and RTM execution costs, and fines refer to 100K. A hold is a tradable tick without an option fill. Temperature 0.5 increased orders per tradable tick from 0.42 to 0.99 while reducing use of all ten slots from 61.4% to 12.4% of active ticks.

## How consistent was the gain?

At 100K, temperature 0.5 averaged $114,816 on seed 42 and $92,254 on seed 43. All five repeat means per seed exceeded that seed's deterministic mean. After averaging repeats within each market, it won 25 of 53 comparisons for seed 42 and 24 of 53 for seed 43. The median paired change was −$2,213 versus a mean of +$13,853. Large gains in a subset of markets drove the improvement. Keep both rules for future comparisons.

## Method

Run `.venv/bin/python op3.py hold_sampling` with the saved E5 weights and original checkpoint CSVs. The [runner](../../experiments/v2/hold_sampling.py) reproduces all six deterministic outcomes market by market before reporting. Temperature 0 in the tables denotes argmax. Standard sampling draws from the masked policy. Temperature 0.5 squares legal probabilities and normalizes them at each decision, including decisions within a tick. Each rule follows its own resulting portfolio trajectory.

Five repeats per randomized rule use paired uniform draws by market, repeat and decision index. Decisions can occur at different ticks across trajectories. The 3,498 episode evaluations reuse 53 validation markets and two training seeds. Repeats measure action randomness and add no independent markets. No retraining, reserved test data or additional markets were used.

[Means](comparison.csv) · [Repeat results](runs.csv) · [Episodes](validation.csv)
