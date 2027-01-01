"""Compare bots on the same recorded runs, with immediate fills at the recorded quotes and one decision per tick.

python bots/backtest.py ../experiments/expert/op3_bot_v3.py bots/op3_bot_v4.py --split validation [--out paired.csv] [--jobs 4]

Each bot makes its decisions with its own code (news, model, optimizer, order batches); only the connection is replaced.
Needs numpy and scipy. Takes about a minute per 100 runs and bot on 4 cores.
"""
import argparse
import csv
import importlib.util
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np

from op3sim.engine import TICKERS, Recordings, Sim
from op3sim.server import rit_security

RUNS = BOTS = None


def load_bot(path):
    spec = importlib.util.spec_from_file_location("bot_" + Path(path).stem, path)
    bot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bot)
    return bot


def play(bot, run):
    """One run, following the loop of the bot's run(). Returns the result of the simulator."""
    sim, var, last, model, rejected = Sim(run), {}, 0, bot.Model(), 0
    while not sim.done:
        sim._advance()
        if sim.done or not sim.tradable: continue
        news = [n for n in sim.news if n["news_id"] > last]
        if news:
            bot.read_news(news, var)
            last = max(n["news_id"] for n in news)
        sec = {k: rit_security(sim, k) for k in TICKERS}
        snap = bot.snapshot(sec)
        if not var or snap is None or sim.tick > bot.LAST_TRADE: continue
        view = model.update(sim.tick, snap[0], snap[2], var)
        for batch in bot.plan(sim.tick, sec, snap, view)[0]:
            for ticker, q, price in batch:
                rejected += sim.order(ticker, "BUY" if q > 0 else "SELL", abs(q), price).status != "TRANSACTED"
        sim.cancel_all()
    return {**sim.result(), "rejected": rejected, "vols": [n["low"] for n in run["news"] if n["kind"] == "current_week"]}


def start(paths):
    global RUNS, BOTS
    RUNS, BOTS = Recordings(), [load_bot(p) for p in paths]


def job(i):
    run = RUNS.load(i)
    return [play(bot, run) for bot in BOTS]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("bots", nargs="+")
    p.add_argument("--split", choices=["all", "train", "validation", "test"], default="validation")
    p.add_argument("--every", type=int, default=1, help="play one run out of this many, for a quick look")
    p.add_argument("--jobs", type=int, default=os.cpu_count())
    p.add_argument("--out", help="write one line per run to this CSV file")
    a = p.parse_args()
    runs = Recordings().select(a.split)[::a.every]
    with Pool(a.jobs, start, (a.bots,)) as pool: res = pool.map(job, runs, chunksize=1)
    names, pnl = [Path(b).stem for b in a.bots], np.array([[r["pnl"] for r in row] for row in res])
    print(f"{len(runs)} {a.split} runs")
    for j, name in enumerate(names):
        x, d, mean = pnl[:, j], pnl[:, j] - pnl[:, 0], lambda k: np.mean([row[j][k] for row in res])
        print(f"{name:<14} mean {x.mean():>10,.0f} +-{x.std(ddof=1) / len(x) ** .5:,.0f}  median {np.median(x):>10,.0f}  worst {x.min():>9,.0f}  "
              f"fees {mean('fees'):,.0f}  fines {mean('fines'):,.0f}  rejected {mean('rejected'):.1f}"
              + (f"  | vs {names[0]}: {d.mean():+,.0f} +-{d.std(ddof=1) / len(d) ** .5:,.0f}, better in {(d > 0).mean():.0%}" if j else ""))
    if a.out:
        with open(a.out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["run_id", "vol_week1", "vol_week2", "vol_week3", "vol_week4", *names])
            w.writerows([row[0]["run_id"], *(row[0]["vols"] + [""] * 4)[:4], *(r["pnl"] for r in row)] for row in res)


if __name__ == "__main__":
    main()
