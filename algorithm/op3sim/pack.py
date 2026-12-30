"""Pack the cleaned recordings into one small file that the simulator loads in about a second.

Run:    python -m op3sim.pack FOLDER        (FOLDER is data/clean)
Needs:  pip install pandas pyarrow          (only for packing, the simulator itself needs numpy)
"""
import json
import sys
from pathlib import Path

import numpy as np

from .engine import DATA_FILE, GREEKS, OPTIONS, TICKS


def carry(a, ok):
    """Repeat the last good row over bad ticks. a is (run, tick, ...), ok is (run, tick)."""
    at = np.where(ok, np.arange(TICKS), 0)
    np.maximum.accumulate(at, axis=1, out=at)
    return a[np.arange(len(a))[:, None], at]


def pack(folder, target=DATA_FILE):
    import pandas as pd
    folder = Path(folder)
    runs = pd.read_parquet(folder / "runs.parquet").sort_values("run_id").reset_index(drop=True)
    ids, n = runs.run_id, len(runs)
    row = pd.Series(range(n), index=ids)

    t = pd.read_parquet(folder / "ticks.parquet")
    r, k = row[t.run_id].to_numpy(), t.tick.to_numpy()
    usable = np.zeros((n, TICKS), bool)
    usable[r, k] = t.usable
    rtm = np.full((n, TICKS, 3), np.nan)
    rtm[r, k] = t[["rtm_bid", "rtm_ask", "rtm_last"]]

    names = list(GREEKS)
    o = pd.read_parquet(folder / "options.parquet",
                        columns=["run_id", "tick", "option", "bid", "ask", "last"] + names)
    r, k = row[o.run_id].to_numpy(), o.tick.to_numpy()
    c = o.option.map({name: i for i, name in enumerate(OPTIONS)}).to_numpy()
    quotes = np.full((n, TICKS, len(OPTIONS), 3), np.nan)
    quotes[r, k, c] = o[["bid", "ask", "last"]]
    greeks = np.full((n, TICKS, len(OPTIONS), len(names)), np.nan)
    greeks[r, k, c] = o[names]

    def cents(a):
        a = carry(a, usable) * 100
        whole = np.round(a)
        if np.nanmax(np.abs(a - whole)) > 1e-6:
            sys.exit("Stopped: some prices are not whole cents.")
        return np.nan_to_num(whole).astype(np.int16)          # 0 = no price yet, like RIT

    news = pd.read_parquet(folder / "news.parquet").sort_values(["run_id", "news_id"])
    # An item becomes visible at the first tick whose news count includes it. first_seen_tick is not used:
    # in b131b5ea it says 74 while the news still listed the older items only.
    shown = np.zeros((n, TICKS), int)
    shown[row[t.run_id], t.tick] = t.news_count
    rank = news.groupby("run_id").cumcount().to_numpy() + 1
    reached = shown[row[news.run_id]] >= rank[:, None]
    if not reached.any(axis=1).all():
        sys.exit("Stopped: some news items were never visible.")
    news["seen"] = reached.argmax(axis=1)
    news = [[dict(zip(("news_id", "tick", "seen", "kind", "low", "high", "headline", "body"), x))
             for x in news.loc[news.run_id == i, ["news_id", "stamped_tick", "seen", "kind", "vol_low",
                                                  "vol_high", "headline", "body"]].values.tolist()] for i in ids]
    arrays = {name: carry(greeks[..., i], usable).round(6).astype(np.float32) for i, name in enumerate(names)}
    np.savez_compressed(target, run_ids=ids.to_numpy(str), quality=runs.quality.to_numpy(str), usable=usable,
                        rtm=cents(rtm), quotes=cents(quotes), news=np.array(json.dumps(news)), **arrays)
    print(f"{n} runs packed into {target} ({Path(target).stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    pack(sys.argv[1])
