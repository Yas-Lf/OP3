# OP3 bot v3 offline verification

The same 53 validation markets as E5 were used in each scenario. No test markets or live API calls were used. All figures are net of fees, spreads and delta fines.

| Scenario | Mean P&L | Profitable markets |
|---|---:|---:|
| [Up to three plans, immediate execution](plans_3_none.csv) | $800,746 | 53 |
| [One plan, immediate execution](plans_1_none.csv) | $801,318 | 53 |
| [One plan, news delayed one tick](plans_1_news.csv) | $796,230 | 53 |
| [One plan, quotes and news delayed one tick](plans_1_quotes_news.csv) | −$384,204 | 0 |

The three-plan replay had median $788,632 and range $164,904–$1,584,613. It beat $400,000 on 47 markets. It averaged 3,594 filled option orders and 294,660 contracts per run. Of active option ticks, 58.5% exceeded the RL wrapper's ten-order budget. A one-cent poorer fill per option share on every contract would cost about $294,660 per run with fills and quantities held fixed. This is a sensitivity calculation only.

## Audit scope

Run `.venv/bin/python -B op3.py benchmark_v3` with NumPy, pandas, PyArrow and SciPy and the [bundled simulator](../../algorithm/). The [adapter](../../experiments/expert/benchmark_v3.py) calls the original news parser, volatility model and portfolio planner in the [historical snapshot](../../experiments/expert/op3_bot_v3.py). It supplies current bid/ask, fees, positions, tick and only news that is stamped, seen live and included in the recorded news count. All 371 validation news records were marked seen live. No future prices, settlement, run ID, precomputed Greeks or labels are passed to the planner. No orders are sent after tick 298. The hardcoded volatility convergence curve is labeled as training-derived, but its fitting data and any previous tuning on these runs are unverified.

The adapter uses OP3Env fills, fines and settlement without the RL sizing menu, order budget, direction lock or automatic hedge. Both accounting engines receive the same attempted orders. Tradable quotes were checked against the packed recording. Same-tick P&L differed by under $0.07 per episode. This checks accounting on identical orders, not independent strategy implementations. No orders rested or were rejected in the immediate scenarios.

The replay serializes orders in batch order with unlimited time and full size at crossing quotes. The live loop uses concurrent requests, deadlines and cancellation. No depth or impact is modeled. The delayed quotes scenario submits the previous tick's plan at current quotes, skips nonconsecutive observations, cancels noncrossing limits immediately and still attempts planned market hedges. It averaged 1,836 unfilled limits, 529 rejections and $460,367 in delta fines. This is a severe stress scenario, not a measured latency model. Neither timing scenario establishes live performance.
