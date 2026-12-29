# Phase 1 · Training duration and credit assignment

**Completed 25 December 2026 · Environment V1 · Feature set 1 · Maskable PPO**

## Research question and decision

Does training longer on the same recorded markets improve performance on other markets? In this experiment, **24 of 25 policies improved from 500K to 1M steps**. Mean validation profit rose from $72,244 to $94,713 over that interval.

We closed Phase 1 at 1M steps because the experiment answered the question. The final checkpoint showed continued improvement, so we have not established a performance ceiling. We deferred 2M training and a wider search of generalized advantage estimation (GAE) settings until after the next model changes.

## Experimental design

We held the [V1 features, architecture and trading rules](V1_FINDINGS.md) fixed. Each combination of five GAE lambda values and five random seeds (42–46) started from scratch. Each policy continued from its own checkpoint. Lambda changes how much later prediction errors influence the learning signal. The reward discount factor stayed at 1.

- **Training** used the same 218 recorded market paths throughout. Replaying a recording lets the policy try different decisions on that path.
- **Evaluation** used deterministic legal actions on the same 53 validation markets and a fixed sample of 53 training markets. The 51 test markets remained reserved.
- **Measurement** used terminal dollar P&L after execution costs and delta fines. Five checkpoints per policy produced 125 evaluations per split. The 6,625 validation outcomes reuse 53 markets, so they are correlated.
- **Budget** totaled 24,985,600 training transitions. Checkpoints fall on complete 4,096-step PPO rollouts. The tables use rounded dollar values.

## Finding 1 · Longer training improved average validation profit

Each row averages all 25 policies. The gap is training-sample P&L minus validation P&L.

| Steps | Training sample | Validation | Gap | Validation fines | Transaction costs |
|---:|---:|---:|---:|---:|---:|
| 65,536 | $30,251 | $22,341 | $7,910 | $42,246 | $21,137 |
| 126,976 | $55,894 | $46,375 | $9,519 | $35,816 | $23,313 |
| 249,856 | $68,972 | $64,134 | $4,838 | $30,545 | $24,544 |
| 499,712 | $75,431 | $72,244 | $3,187 | $25,534 | $26,230 |
| 999,424 | $95,960 | $94,713 | $1,247 | $14,515 | $28,179 |

The final gap was small and validation profit was still rising. We saw no clear sign of overfitting in these averages. Repeated comparisons on the same validation markets can still favor settings that happen to suit those markets. Final performance on fresh markets remains unknown.

Average delta fines fell by $27,731 while transaction costs rose by $7,042. Lower fines accounted for about 38% of the $72,372 net improvement. To understand the underlying behavior, we need to examine positions and hedge capacity around the times when fines occurred.

## Finding 2 · Lambda 0.90 and 0.93 finished close together

At 999,424 steps, each row summarizes five seeds. Seed SD measures variation in mean P&L between trained policies. Average P10 is the mean of their individual 10th-percentile market outcomes.

| GAE λ | Mean validation P&L | Seed SD | Average P10 | Mean fines | Option fills per episode |
|---:|---:|---:|---:|---:|---:|
| 0.90 | $101,833 | $6,541 | $33,337 | $8,205 | 284.9 |
| 0.93 | $102,118 | $3,842 | $39,795 | $11,135 | 291.1 |
| 0.95 | $98,562 | $10,354 | $26,486 | $16,798 | 294.9 |
| 0.97 | $91,286 | $6,410 | $22,747 | $18,398 | 295.6 |
| 0.99 | $79,766 | $4,531 | $12,328 | $18,041 | 290.7 |

Lambda 0.93 led by only $285 over 0.90, much less than the variation across seeds. We will use 0.93 as the working reference for its consistency and retain 0.90 as a comparison because it incurred the lowest fines. Both traded frequently. The strongest individual checkpoint (0.90, seed 42) averaged $109,819. For future comparisons, use the five-seed means rather than selecting one favorable seed.

![Validation profit, training minus validation profit, and final profit by lambda with seed standard deviations](../results/phase_1/curves.png)

## Next comparison

First examine how V1 manages option inventory and hedge capacity on matched markets. When testing a V2 change, keep the market split, seeds, training budget and scoring rules fixed where possible. Record any changes to the environment or features explicitly. Compare mean profit, downside outcomes and fines at the same checkpoint before extending training. Reserve the test set until selection is complete.

## Evidence and reproduction

The repository preserves a fixed snapshot under [results/phase_1](../results/phase_1/). Use the [five-seed comparison](../results/phase_1/comparison.csv) for the tables, [individual checkpoints](../results/phase_1/progress.csv) for paired seed comparisons and the [manifest](../results/phase_1/manifest.json) for the split IDs, training sample, source hashes and settings.

After [installing the ML dependencies](README.md), run the following from the repository root on macOS or Linux.

```sh
sh scripts/run_phase1.sh --workers 3
```

The runner writes to the separate, Git-ignored directory `models/phase_1/`. Follow live progress with `tail -f models/phase_1/runner.log`. Each completed checkpoint includes the policy, recovery state, per-market scores and summary. Rerunning the same command skips completed checkpoints and repeats interrupted segments from the last saved checkpoint. Only load trusted local checkpoints. Archive the local output directory before changing code or data for a new experiment.
