# E5 through one million market ticks

The 250K deterministic policy had the highest mean validation P&L and the lowest seed standard deviation ($3,070). Temperature 0.5 was within $438 there. At 1M the two rules were within $40. These differences are small compared with variation across seeds.

| Market ticks | Deterministic | Temperature 0.5 | Standard sampling |
|---|---:|---:|---:|
| 100K | $83,496 | $92,116 | $35,914 |
| 250K | $102,079 | $101,641 | $62,694 |
| 500K | $77,553 | $78,849 | $51,665 |
| 750K | $87,232 | $83,360 | $57,829 |
| 1M | $97,403 | $97,443 | $71,359 |

From 250K to 1M, deterministic orders per tradable tick rose from 0.86 to 2.02. Mean execution costs rose from $32,377 to $55,843 and delta fines from $4,355 to $9,139. Losing episodes increased from 6.6% to 11.3%. The fixed training sample also declined over this interval. There is no clear widening training advantage. Costs help explain the result, but the comparison does not isolate their causal effect.

Keep 250K as a reference for a paired lower-lambda comparison. Standard sampling achieved its best mean at 1M, so judge checkpoint trends separately by execution method. Selection on these same validation markets can overstate future performance.

## Reproduction and recovery

See [study design](../../models/V2.md). Seeds 42–45 used GAE lambda 0.93 and stochastic PPO. Each checkpoint used 53 training and 53 validation markets per seed with one deterministic replay and five for each randomized method. These 23,320 episode evaluations reuse markets. Test and extra markets remain unused.

After interruption, all four runs resumed from saved states. Seeds 44 and 45 encountered a PyTorch categorical probability validation error after 500K. The [recovery runner](../../experiments/v2/resume_e5.py) discards cached probabilities before mask changes so the library validates the new logits without stale probabilities. The original worker pool reported the earlier failures after seeds 42 and 43 completed. Both recovered seeds completed separately. All 20 checkpoints loaded with finite weights and correct decision counts. Each final policy matched its recovery snapshot. The [regression test](../../tests/test_long_e5.py) compares probabilities, entropy and gradients on valid inputs.

Run `.venv/bin/python op3.py long_e5_report` against the local archive to regenerate [comparison](comparison.csv), [per-seed results](seeds.csv) and [training diagnostics](diagnostics.csv). Scores weight seeds equally. Median and P10 are averages of per-seed statistics. Diagnostics average the last 25 rollouts at each checkpoint except cumulative counters.
