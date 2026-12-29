# E5 lower GAE lambda at 250K market ticks

| Lambda | Deterministic | Temperature 0.5 | Standard sampling |
|---|---:|---:|---:|
| 0.93 reference | $102,079 | $101,641 | $62,694 |
| 0.90 | $77,388 | $83,641 | $55,773 |
| 0.85 | $117,612 | $117,380 | $90,898 |
| 0.80 | $105,786 | $115,146 | $100,895 |

Mean validation P&L across seeds 42–45. The 0.85 deterministic policy gained $15,533 on average and improved on every matched seed. Loss frequency dropped from 6.6% to 3.8%, but the standard deviation across seed means increased from $3,070 to $12,521. Execution costs fell from $32,377 to $20,975 while delta fines rose from $4,355 to $5,597.

At 0.85, temperature 0.5 gave up $232 in mean P&L while reducing holds from 92.3% to 79.7% and orders per active tick from 6.39 to 3.71. At 0.80 the same rule beat its 0.93 counterpart on all four seeds and had a lower seed standard deviation than 0.85 ($6,221 versus $14,129). Keep both candidates for confirmation. The four seeds and reused validation markets cannot establish a definitive optimum.

## Protocol

Twelve fresh training runs used the [E5 design](../../models/V2.md), the existing categorical cache fix, gamma 1 and the frozen training cohort. Only lambda varied among new arms. The archived 0.93 reference uses identical markets and matching seeds. Budgets match market time. Mean decision counts differed, including 741,376 at 0.85 versus 1,085,440 at 0.93. Each policy saved 100K and 250K weights. Only 250K was scored here.

Each arm used 53 fixed training markets and 53 validation markets, with one deterministic and five replays per sampling method. The 13,992 new episodes reuse those markets. Test and additional markets stayed reserved. P10 averages seed-specific episode percentiles. Seed wins compare means under the same rule. Train gap is training minus validation P&L.

For a fresh archive run the first two commands for each of 0.90, 0.85 and 0.80. Existing local archives are protected against overwrite. The report also requires the saved 0.93 study.

```sh
.venv/bin/python op3.py lower_lambda train --lam 0.85
.venv/bin/python op3.py lower_lambda evaluate --lam 0.85 --target 250000
.venv/bin/python op3.py lower_lambda_report
```

[Comparison](comparison.csv) · [Seed results](seeds.csv)
