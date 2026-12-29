# Phase 2 · How three V1 policies trade

**Behavioral sample · 28 December 2026 · 999,424 training steps**

## Question and answer

When two agents trade equally often, what distinguishes their outcomes? In this sample the clearest difference was **how large delta violations became**. The two most active agents each filled 15,744 option orders, yet one paid nearly twice as much per fined tick. The next experiment should measure the choices available when the RTM hedge runs out of room before introducing a new penalty or discouraging frequent trading.

## Evidence

We replayed the same 53 frozen validation markets with deterministic masked actions. Each column represents one selected checkpoint, identified by GAE lambda and seed. The first represents the leading Phase 1 setting, the second had the highest individual Phase 1 mean, and the third provides a weaker comparison at the same seed as the second. All 159 replays reproduced the recorded P&L, transaction costs, fines and fill counts.

| Per episode unless specified | λ .93 / 43 | λ .90 / 42 | λ .99 / 42 |
|---|---:|---:|---:|
| Mean terminal P&L | $106,840 | $109,819 | $79,042 |
| Profitable markets | 53/53 | 52/53 | 50/53 |
| Worst P&L | $11,407 | −$3,414 | −$106,406 |
| Option fills | 297.1 | 271.9 | 297.1 |
| Fees and spreads | $26,474 | $27,745 | $27,046 |
| Delta fines | $7,458 | $8,109 | $14,941 |
| Fined ticks / all ticks | 4.8% | 6.1% | 4.9% |
| Dollars per fined tick | $524 | $444 | $1,023 |
| Share of fine dollars in week four | 31% | 32% | 74% |

The .93 and .99 checkpoints incurred fines on 754 and 774 ticks respectively, out of 15,810 each. The difference in mean fines explains about $7,483 of their $27,798 mean P&L gap arithmetically. Most of the difference remains even before fines. These comparisons cannot establish what caused a policy to outperform another.

## How the policies build inventory

| Measure | .93 / 43 | .90 / 42 | .99 / 42 |
|---|---:|---:|---:|
| Most frequently traded option (% of fills) | RTM48P (17.7%) | RTM49P (34.4%) | RTM51C (17.5%) |
| One-contract orders (% of fills) | 46.4% | 23.4% | 34.2% |
| 100-contract orders (% of fills) | 15.7% | 20.1% | 13.7% |
| 100-contract orders (% of volume) | 69.0% | 74.7% | 60.0% |
| Volume reducing an existing position | 32.2% | 34.5% | 32.1% |
| Markets with absolute net ≥900 at tick 10 | 47/53 | 41/53 | 29/53 |
| Ticks with gross ≥2,250 contracts | 57.3% | 43.1% | 68.2% |
| Ticks with RTM at ±50,000 shares | 21.1% | 20.5% | 13.5% |

**Order count can obscure exposure.** The .93 policy often trades a single contract, yet large orders dominate its volume. In 47 markets it already used at least 90% of net capacity at tick 10, including 20 net short and 27 net long. A reduction in net exposure can still raise gross exposure if the trade opens a position in another option.

**Does the agent follow the announced-volatility gap?** Among fills with reliable implied volatility, the agents bought below or sold above current announced volatility on 51.4%, 56.2% and 57.9% of fills respectively, in table order. The lowest-profit policy had the highest agreement. This simple comparison ignores remaining weeks, spreads and existing inventory. It cannot tell us whether a trade was mispriced or whether a policy understood an announcement.

## Worked example · When the hedge runs out of room

[Open the interactive replay](../results/phase_2/example.html) or [download the CSV](../results/phase_2/example.csv). We deliberately selected the market with the largest cumulative fine for .93 / 43. This is a stress case. The replay opens at tick 57 with this policy selected. Open the HTML file locally in a browser.

| Tick | Option order | Net | Gross | RTM shares | Residual delta | Tick fine |
|---:|---|---:|---:|---:|---:|---:|
| 10 | Sell 100 RTM50P | −900 | 900 | −42,249 | 0.34 | $0 |
| 32 | Buy 1 RTM52P | −999 | 1,001 | −50,000 | 3,634 | $0 |
| 33 | Buy 1 RTM52P | −998 | 1,002 | −50,000 | 7,884 | $88 |
| 57 | Buy 1 RTM52P | −994 | 1,036 | −50,000 | 25,079 | $1,808 |
| 149 | Sell 5 RTM51P | 613 | 2,479 | −47,160 | −0.49 | $0 |
| 299 | Settlement | 858 | 2,314 | −50,000 | 16,238 | $924 |

At ticks 32 and 33, buying one put opened more RTM52P exposure while bringing the signed net count closer to zero. RTM was already at its short limit. At tick 57 the portfolio exceeded the 7,000 delta allowance by about 18,079 shares, costing $1,808 in one second. The fine belongs to the whole portfolio. We cannot attribute it to the single put.

| Same market | Terminal P&L | Fines | Fees and spreads |
|---|---:|---:|---:|
| .93 / 43 | $35,949 | $48,927 | $13,882 |
| .90 / 42 | $88,836 | $4,008 | $26,791 |
| .99 / 42 | $40,671 | $0 | $27,326 |

The policy with zero fines did not earn the most. A useful follow-up is to compare the legal recovery orders at the first breach, their projected post-hedge deltas and their execution costs. That would separate a lack of feasible alternatives from a choice to recover slowly. Compare this across seeds before changing V2.

## How to audit the sample

- [Episode data](../results/phase_2/episodes.csv) contains one row per policy and market. Divide pooled counts by pooled totals for percentages. Volume counts absolute contracts. A reversal counts only the portion offsetting an existing position as closed. Reliable fills with zero gap count in the denominator only.
- [Option data](../results/phase_2/options.csv) separates order frequency, absolute volume and signed flow for each contract. Signed flow excludes settlement.
- Tick inventory is after the order and hedge, before settlement. Tick P&L extends to the next mark or settled cash. Costs and fines are already included. All recorded ticks count toward utilization, including carried states on gaps.
- Run `.venv/bin/python op3.py phase2` with the three local [Phase 1 checkpoints](PHASE_1.md) to rebuild the CSVs. No training or expanded/test markets are used. The policies were selected using these validation markets, so this is exploratory evidence.
