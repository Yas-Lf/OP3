# OP3 | First Maskable PPO experiments

**24 December 2026 · Environment V1 · Feature set 1 · PPO-001 through PPO-004**

## Presentation summary

**Can a policy learn when, what and how much to trade while the simulator handles hedging?** We trained four policies on recorded RIT options markets and compared their final wealth against a fixed-size volatility strategy on the same 53 validation markets.

**PPO-004 earned $52,576 on average**, a $47,019 improvement over the baseline. It finished profitable in **50 of 53** markets and beat the baseline in **42 of 53**. PPO-003 had the highest median, but its lower-tail results were weaker. We would carry both forward to study that difference.

This is an early validation result. We tried two random seeds and selected the leader on these same 53 markets. The 51 test markets remain reserved for a frozen policy. The team's roughly $400,000 competitive reference comes from case experience. None of these policies reached it on any validation run.

## Results on identical market paths

All dollar figures refer to one simulated episode, rounded to the nearest dollar. Terminal profit and loss (P&L) includes fills, fees, hedge transactions, delta fines and settlement. P10 is the 10th percentile across markets, a measure of weaker outcomes. It is neither the worst loss nor a confidence bound.

| Policy | Seed | GAE λ | Mean P&L | Median | P10 | Profitable / 53 | Beat baseline / 53 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline, 10 contracts | — | — | $5,557 | $17,521 | −$46,882 | 32 | — |
| PPO-001 | 42 | .97 | $28,533 | $44,858 | −$82,684 | 36 | 33 |
| PPO-002 | 42 | .95 | $30,949 | $30,137 | −$22,464 | 39 | 36 |
| PPO-003 | 43 | .97 | $47,477 | **$64,966** | −$33,780 | 42 | **43** |
| PPO-004 | 43 | .95 | **$52,576** | $46,460 | **$7,526** | **50** | 42 |

The [baseline](../environment/op3_baseline.py) selects the largest reliable absolute volatility gap weighted by vega. It buys 10 contracts when implied volatility is below announced volatility and sells 10 when above. PPO can also change size, so this comparison cannot isolate the contribution of trade selection. The $15,802 baseline reported for all 322 markets uses a different sample. The earlier $25,160 figure also predates delta fines.

### What changed between models?

We repeated each generalized advantage estimation (GAE) setting with two seeds. The seed affects initialization, exploration, run order and minibatches. Lambda controls how strongly later prediction errors influence the current action's learning signal. Higher values put more weight on later errors. The discount factor stayed at 1.

| Policy | Mean option fills | Mean delta fines | Mean P&L before delta fines¹ |
|---|---:|---:|---:|
| Baseline | 241.3 | $15,692 | $21,249 |
| PPO-001 | 285.1 | $51,518 | $80,051 |
| PPO-002 | 291.5 | $23,185 | $54,134 |
| PPO-003 | 280.4 | $31,242 | $78,719 |
| PPO-004 | 280.5 | $11,195 | $63,771 |

¹ Final P&L plus the recorded fine on the same trades. This calculation does not predict behavior if we retrained without fines.

- **Exposure management warrants investigation.** With seed 43, PPO-003 and PPO-004 averaged almost identical fill counts. PPO-003 earned about $14,948 more before fines, then paid about $20,047 more in fines. This reversed their ranking. Frequent trading is expected in OP3. Fill counts alone tell us little about sizes, inventory or hedging costs.
- **The lambda result is preliminary.** Moving from .97 to .95 raised mean P&L by $2,416 and $5,099 within the two seeds. Changing seeds moved the mean by roughly $19,000–$22,000 at fixed lambda. Two seeds cannot establish a generally superior setting.
- **The portfolio is the unit of evaluation.** Overlapping trades share hedges and limits. The 3-, 15- and 30-tick portfolio changes and settlement outcomes do not identify the contribution of a single trade. No counterfactual trade reward was used.

## Data and evaluation protocol

Of 331 recordings, 257 were complete, 65 had minor gaps and 9 were excluded as incomplete. Each run stays in one split. Convert the first eight hexadecimal digits of the run ID to an integer and take its remainder modulo 100.

| Bucket | Runs | Use |
|---|---:|---|
| 0–69 | 218 | Fit policy and critic |
| 70–84 | 53 | Compare final checkpoints with deterministic masked actions |
| 85–99 | 51 | Reserved for later model evaluation |

Each of eight simulator instances independently shuffles its training IDs without replacement per cycle. Their samples can overlap. The 65,536 transitions per model are about 220 episode equivalents. They do not guarantee coverage of every training market. We reloaded the final checkpoint for scoring and checked that unscaled cumulative reward matched settled cash on each validation run.

## How one decision works

1. Observe the current market and positions. The actor scores 121 choices. Index 0 holds. The remaining choices combine ten securities, buy or sell, and sizes 1, 5, 10, 25, 50 or 100 contracts. The mask removes illegal choices before sampling during training or choosing the highest probability during validation.
2. Execute at most one option order at the current bid or ask. Hedge the **whole book** toward zero delta in RTM during the same tick, even after holding. The agent never chooses the hedge. Unusable ticks allow only hold, skip hedging and carry the last usable marks.
3. Apply the fine once to cash. RTM is limited to 50,000 shares and options to 2,500 gross and 1,000 net contracts. If drift leaves the hedge unable to restore ±7,000 delta, an option order may remain outside only if it strictly improves on holding. The replay uses $0.10 per excess delta share per second, including carried exposure on gaps. The actual instructor rate is unverified.
4. Advance one tick. The last option order is allowed at 298. Tick 299 hedges if usable and settles options at intrinsic value and RTM at the last trade price. The cutoff and final hedge are replay assumptions. Immediate fills omit latency, depth and price impact.

With net liquidation value denoted by V, the training reward is **(V next − V current) / 10,000**. On the final transition, V next is settled cash. Starting flat, the undiscounted reward sum times 10,000 equals final P&L. Edge, residual risk and limit usage have zero shaping weights. No future evaluation window enters the observation or reward.

## Model card

| Component | First experiment |
|---|---|
| Implementation | SB3-Contrib MaskablePPO 2.6.0, Stable-Baselines3 2.6.0, Gymnasium 1.1.1, PyTorch 2.8.0, CPU |
| Actor | 104 inputs → 128 tanh → 128 tanh → 121 action scores |
| Critic | Separate 104 → 128 tanh → 128 tanh → 1 estimate of remaining scaled return |
| Rollout | 8 environments × 512 transitions = 4,096 per update, 16 updates |
| Optimization | Learning rate 0.0003, minibatch 256, 5 epochs per rollout |
| PPO | Clip range 0.2, entropy coefficient 0.01, value coefficient 0.5, maximum gradient norm 0.5 |
| Credit assignment | Discount γ = 1, GAE λ = 0.95 or 0.97, no fixed holding horizon |
| Memory | Feedforward, current snapshot only. Inventory reflects previous actions. No explicit market history. |

## Feature dictionary · version 1

The network receives 104 floating-point inputs. Recorded columns supply quotes, Greeks and aligned announcements. The adapter calculates spreads, time and volatility gaps. The simulator supplies positions and exposures. The legality mask is separate. Fixed scales require no fitting to validation data and do not clip values. Indices below start at zero.

| Index | Input | Transformation |
|---|---|---|
| 0 | Episode progress | tick / 299 |
| 1 | Week progress | (tick mod 75) / 75 |
| 2 | Usable market | 1 if usable, else 0 |
| 3 | RTM mid | (mid − 50) / 5 |
| 4 | RTM spread | (ask − bid) × 10 |
| 5 | Announced volatility | Decimal, e.g. 0.25 for 25% |
| 6 | Next-week forecast available | 1 if both bounds are finite |
| 7, 8 | Forecast low, high | Decimal bounds, both zero if unavailable |
| 9 | RTM position | Signed shares / 50,000 |
| 10 | Portfolio delta | Shares of delta / 10,000 |
| 11 | Portfolio vega | Aggregate vega / 10,000 |
| 12 | Option gross | Sum of absolute contracts / 2,500 |
| 13 | Option net | Sum of signed contracts / 1,000 |

**Indices 14–103** repeat nine features for each security in order: RTM48C, RTM48P, RTM49C, RTM49P, RTM50C, RTM50P, RTM51C, RTM51P, RTM52C, RTM52P. For security number j starting at zero, add the offset below to 14 + 9j.

| Offset | Input | Transformation |
|---|---|---|
| 0 | Option mid | mid / 5 |
| 1 | Spread | (ask − bid) × 10 |
| 2 | Implied volatility reliable | 1 if reliable, else 0 |
| 3 | Volatility gap | (implied − announced) × 10, zero if unreliable |
| 4 | Delta | Per-share delta |
| 5 | Vega | Per-share vega × 10 |
| 6 | Gamma | Per-share gamma |
| 7 | Theta | Per-share theta |
| 8 | Position | Signed contracts / 1,000 |

All four Greeks use announced volatility when implied volatility is unreliable. For example, reliable IV of 22% against announced volatility of 25% produces −0.30 at offset 3. The snapshot omits cash, NLV, explicit past returns and estimated remaining-life volatility.

## How to build on this reference

1. Hold environment and features fixed. Save periodic checkpoints, compare additional seeds and plot validation mean, P10 and fines against steps. Include a size-aware baseline.
2. Inspect positions, RTM saturation and fine timing in matched runs. Investigate why similar trade counts produce different costs.
3. Evaluate a separate feature version with trailing realized volatility or expected remaining-life variance using only announcements available at decision time. Change one feature group at a time.
4. Add independent training markets when training gains outpace validation or seed variability persists. Preserve the original comparison cohort. Freeze the selection rule before opening the test set.

### Reproduction and evidence

See [setup and registry](README.md), [simulator rules](../environment/ENVIRONMENT_SPEC.md), [feature code](../environment/op3_gym.py) and [training code](../experiments/v1/train.py). The [paired CSV](v1-paired-results.csv) preserves each market's final P&L, fines and option fills for all five strategies. Each row represents one validation run. The [live leaderboard](validation.csv) can change with new trials.

To repeat PPO-004 after setup, run the following with a fresh name. Use the seed and lambda table above for the other trials. The explicit step count matters because the CLI default is longer.

```sh
.venv/bin/python op3.py train replicate-004 --steps 65536 --seed 43 --gae .95 --width 128
.venv/bin/python op3.py compare
```

Recorded Git base `a4bb9de4fbbaf112fde33e9ff6dfc53383fec518` predates local training changes. Use the source snapshots in each local run directory for exact provenance. Checkpoints and run directories are Git-ignored. The recorded combined dataset SHA-256 is `7982a5820749454b776e7fe8b630d0bdf39b53e345f1fc1a970f313e4c0383a5`.
