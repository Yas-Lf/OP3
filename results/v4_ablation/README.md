# V4 component review

**Keep full V4 as the benchmark.** The data support estimating the shock, blending old and new announcements, learning convergence duration and tracking individual strikes. An eight-point duration grid deserves consideration only if forecast computation matters. The measured saving was 54 microseconds per update. Shortening the forecast alone saved almost no time.

All changes are relative to $994,763 mean net terminal P&L on 84 validation markets, one plan per eligible tick. Each variant starts from a fresh account. The optimizer, hedge and orders respond to its own portfolio. The special announcement calculation remains intact except where specified.

| Variant | Change tested | Mean change | Simultaneous 95% interval |
|---|---|---:|---:|
| no_shock | Ignore the inferred shock during the week | −$253,356 | −$286,702 to −$220,011 |
| no_blend | Use new AV immediately in weekly model | −$126,086 | −$158,249 to −$93,923 |
| prior_only | Retain shock sign but freeze duration and bump beliefs at their priors | −$85,184 | −$105,785 to −$64,582 |
| fixed_end | Assume convergence ends at 62 ticks | −$67,649 | −$85,167 to −$50,131 |
| five_only | Use only the fifth forecast value | −$51,179 | −$66,787 to −$35,571 |
| equal_weights | Average eight values equally | −$39,239 | −$53,466 to −$25,011 |
| no_bumps | Collapse the bump model to a single zero state | −$37,480 | −$49,899 to −$25,061 |
| common | Average forecast IV across strikes at each horizon | −$26,607 | −$37,663 to −$15,552 |
| no_jump | Value at current strike IV on the three announcement ticks | −$11,976 | −$34,457 to +$10,506 |
| one_tick | Only the next forecast | −$8,974 | −$17,119 to −$829 |
| raw_iv | Skip ordinary-tick realized variance adjustment | −$3,076 | −$8,964 to +$2,812 |
| coarse | Eight candidate durations instead of 30, step 6 instead of 1.5 | −$1,185 | −$6,225 to +$3,854 |
| charge_exit | Restore full estimated exit cost on final two trading ticks | −$469 | −$1,261 to +$323 |
| unit_realized | Assume realized volatility equals announced rather than 97% | −$36 | −$3,326 to +$3,254 |
| three_ticks | Weights 60%, 24%, 16% over three ticks | +$19 | −$3,856 to +$3,895 |
| exit25 | Estimate 25% of exit costs instead of 20% | +$2,419 | −$1,835 to +$6,673 |

Effects overlap and cannot be added. An interval crossing zero leaves the effect unresolved. Results are exploratory because these markets were previously inspected. No reserved outcomes were used. This measures immediate full fills without market impact or latency. It does not verify the simulator's generating formula.

[All market results](markets.csv) · [Summary and timing](summary.csv) · [Runner](../../experiments/expert/v4_ablation.py)

Run `.venv/bin/python op3.py v4_ablation` with the exact reviewed source at `algorithm/bots/op3_bot_v4.py`. The runner checks its SHA-256 before applying isolated in-memory changes. V3 is archived under experiments/expert for prior studies. Resample complete paired markets 20,000 times using seed 2026. Simultaneous intervals use the largest absolute standardized centered deviation across the menu. Timing is median per-market median CPU microseconds inside Model.update, including IV inversion and excluding optimization and execution. Timings vary by machine and load. NumPy emitted matrix operation warnings. Forecast outputs were checked for finiteness on every update. No rejected or resting orders occurred, and the two ledgers agreed within $0.09 throughout the 1,428 terminal comparisons.
