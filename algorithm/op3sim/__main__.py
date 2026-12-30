"""Command line: python -m op3sim [strategy.py] [options]"""
import argparse
import random
import time
import webbrowser

from .engine import DELTA_BAND, FINE_RATE, Recordings
from .server import serve
from .session import MAX, Session, load_strategy, summary


def main():
    p = argparse.ArgumentParser(prog="python -m op3sim", description="Replay recorded OP3 runs in a random order.")
    p.add_argument("strategy", nargs="?", help="Python file with on_tick(sim); leave out to connect through the API")
    p.add_argument("--fast", action="store_true", help="no dashboard: play --runs runs at once and print the results")
    p.add_argument("--runs", type=int, help="stop after this many runs (with --fast, default: every selected run)")
    p.add_argument("--seed", type=int, help="repeat a given order; printed at the start of every session")
    p.add_argument("--split", choices=["all", "train", "validation", "test"], default="all")
    p.add_argument("--quality", choices=["all", "complete", "minor_gaps"], default="all")
    p.add_argument("--run", metavar="ID", help="play only the run whose id starts with this")
    p.add_argument("--speed", default="1", help="ticks per second, or max (default 1, like RIT)")
    p.add_argument("--delta-band", type=float, default=DELTA_BAND, help="allowed portfolio delta, in shares (default 7000)")
    p.add_argument("--fine-rate", type=float, default=FINE_RATE,
                   help="dollars per tick for each share of delta outside the band (default 0.10, which is 10%% per second)")
    p.add_argument("--delta-from", choices=["implied", "announced"], default="implied",
                   help="volatility used for the option deltas (default: implied, announced where it is blank)")
    p.add_argument("--break", dest="pause", type=float, default=3.0, help="seconds between two runs (default 3)")
    p.add_argument("--port", type=int, default=9999, help="default 9999, the port of the RIT client")
    p.add_argument("--out", metavar="FILE", help="add one line per finished run to this CSV file")
    p.add_argument("--autostart", action="store_true", help="start without waiting for the Start button")
    p.add_argument("--no-browser", action="store_true", help="do not open the dashboard")
    a = p.parse_args()
    if a.fast and not a.strategy:
        p.error("--fast needs a strategy file")
    if a.runs is not None and a.runs < 1:
        p.error("--runs must be at least 1")
    if a.delta_band <= 0 or a.fine_rate < 0:
        p.error("--delta-band must be positive and --fine-rate cannot be negative")
    try:
        speed = MAX if a.speed == "max" else float(a.speed)
        if not (0 <= speed <= 100 or speed == MAX):
            raise ValueError
    except ValueError:
        p.error("--speed must be a number from 0 to 100, or max")

    strategy = load_strategy(a.strategy) if a.strategy else None
    recordings = Recordings()
    indexes = recordings.select(a.split, a.quality, a.run)
    seed = random.randrange(10 ** 6) if a.seed is None else a.seed
    session = Session(recordings, indexes, seed, strategy, a.runs or (len(indexes) if a.fast else None), speed,
                      a.pause, a.out,
                      dict(delta_band=a.delta_band, fine_rate=a.fine_rate, delta_from=a.delta_from))
    print(f"{len(indexes)} recorded runs, random order with seed {seed}")
    if a.fast:
        start = time.perf_counter()
        report(session.run_all(), time.perf_counter() - start)
        return

    url = serve(session, a.port)
    print(f"Dashboard  {url}\nAPI        {url}/v1  (same calls as the RIT client, any X-API-Key)\nCtrl+C to stop")
    if a.autostart:
        session.start()
    if not a.no_browser:
        webbrowser.open(url)
    try:
        session.run_clock()
    except KeyboardInterrupt:
        print()
        report(session.results)


def report(results, seconds=None):
    s = summary(results)
    if not s["runs"]:
        return
    print(f"\n{s['runs']} runs" + (f" in {seconds:.1f} s" if seconds else ""))
    for label, key in (("Mean P&L", "mean"), ("Median", "median"), ("Std deviation", "std"), ("Best", "best"),
                       ("Worst", "worst"), ("Fees per run", "fees"), ("Fines per run", "fines")):
        print(f"  {label:<20}{s[key]:>14,.2f}")
    print(f"  {'Profitable runs':<20}{s['profitable']:>14.0%}")
    print(f"  {'Outside delta band':<20}{s['ticks_outside_band']:>14.1f} ticks per run")
    worst = sorted(results, key=lambda r: r["pnl"])[:3]
    print("  Worst runs: " + ", ".join(f"{r['run_id'][:8]} ({r['pnl']:,.0f})" for r in worst))


if __name__ == "__main__":
    main()
