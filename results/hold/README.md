# V2 hold initialization and delta masking

E4 had the highest mean validation P&L at 100K market ticks. It traded on only 4% of tradable ticks, but still placed 6.20 option orders per active tick. The main change was how often it entered the market.

All four configurations used the same 218 training and 53 validation markets from V1, a buffered hedge, a ten-order cap and a same-tick direction lock per option. Delta fines applied throughout. The 30% setting initializes the trainable finish bias on training openings. See the [experiment design](../../models/V2.md).

## Deterministic validation at 100K

| Arm | Delta mask | Initial finish | Seed 42 | Seed 43 | Mean | Hold | Orders per active tick | Mean delta fines |
|---|---|---|---:|---:|---:|---:|---:|---:|
| E1 | On | Default | $60,248 | $6,719 | $33,483 | 61.5% | 9.18 | $28,233 |
| E2 | On | 30% | −$53,866 | $45,169 | −$4,349 | 98.2% | 6.88 | $83,395 |
| E3 | Off | Default | −$84,085 | $71,056 | −$6,515 | 63.0% | 9.22 | $21,113 |
| E4 | Off | 30% | $54,142 | $68,271 | $61,206 | 96.0% | 6.20 | $18,485 |

Dollar amounts are per episode. Active-tick order counts pool both seeds. A hold means no option fill, even if RTM hedging occurred.

![Training and validation curves](curves.png)

E4 made no validation trades at 25K, earned $42,258 at 50K and $61,206 at 100K. Both final policies traded on every market opening. Check whether gains depend on those opening positions before scaling training.

With the delta mask off, moving from E3 to E4 reduced mean option costs from $97,222 to $9,069 per episode. E4 averaged 4.06 policy requests per active tick because large requests can generate multiple orders. It voluntarily stopped on 68.6% of active ticks and exhausted the budget on 31.3%, averaged across seeds. No same-tick reversals were detected.

The final E4 training interval had 26.3% holds under sampling. Deterministic validation chose the highest-probability action and held 96.0% of the time. Compare sampled and deterministic evaluation on identical markets before attributing the gap to action selection alone.

Two seeds give limited evidence. E3 beat E4 on seed 43, and E2 shows that holding frequently can coexist with large fines. Equal market time also yielded different PPO decision counts, averaging 340K for E4 and 645K for E3. The shared direction lock was not evaluated independently. The reserved test split and additional markets remain unused.

[Checkpoint averages](comparison.csv) · [Individual policies](runs.csv) · [Market outcomes](validation.csv)
