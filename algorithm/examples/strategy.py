"""Example strategy loaded by the simulator. It shows the calls; it is not a recommendation.

Watch it:  python -m op3sim examples/strategy.py --speed 5 --autostart
Test it:   python -m op3sim examples/strategy.py --fast

When an option's implied volatility is far from the announced one, buy the cheap option or sell
the expensive one, then hedge the portfolio delta with RTM.
"""
MIN_GAP = 0.03          # volatility difference needed to trade
SIZE = 10               # contracts per order


def on_start(sim):
    """Called once at the start of every run. Reset your own variables here."""


def on_tick(sim):
    """Called at every tick that has a recorded price."""
    vol = sim.announced_vol
    known = [o for o in sim.options.values() if o.implied_vol is not None]
    if vol and known:
        best = max(known, key=lambda o: abs(o.implied_vol - vol) * o.vega)
        if best.implied_vol - vol > MIN_GAP:
            sim.sell(best.ticker, SIZE)
        elif vol - best.implied_vol > MIN_GAP:
            sim.buy(best.ticker, SIZE)
    if abs(sim.portfolio_delta) > 1000:
        sim.target("RTM", sim.position("RTM") - sim.portfolio_delta)


def on_end(sim):
    """Called after settlement. sim.nlv is the final P&L of the run."""
