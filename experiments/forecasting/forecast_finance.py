"""Phase 3F. Replay the fixed 3E menu, then run isolated foresight diagnostics."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json

import numpy as np
import pandas as pd

from benchmark_v3 import bot, replay
from forecast_replay import cases, execute, WINDOWS
from profit_periods import DATA, LOCAL, OUT, ledger, splits, period

KEY = ["horizon", "model", "window", "alpha"]


def drawdown(changes):
    path = np.r_[0., np.cumsum(changes)]
    return np.max(np.maximum.accumulate(path) - path)


def evaluate(job):
    rid, h, model, window, alpha = job
    ticks = []
    result, applied = execute(job, ledger(rid, ticks))
    changes = [r["pnl"] for r in ticks]
    fees, spread, fines, volume = (sum(r[k] for r in ticks) for k in
                                   ("fees", "spread", "fines", "contracts"))
    assert abs(sum(changes) - result["pnl"]) < 1e-5
    assert volume == result["contracts"] and abs(fines - result["fines"]) < 1e-5
    assert result["rejected"] == result["resting"] == 0
    return dict(run_id=rid, horizon=h, model=model, window=window, alpha=alpha,
                applied=applied, pnl=result["pnl"], drawdown=drawdown(changes),
                fees=fees, spread=spread, fines=fines, contracts=volume,
                orders=result["orders"], rtm_orders=result["rtms"],
                reconciliation=abs(result["other"] - result["pnl"]))


@lru_cache(None)
def future_iv():
    # Accessed only in the separate oracle process pool. No oracle data in the policy inputs.
    frame = pd.read_parquet(LOCAL/"validation.parquet", columns=["run_id","tick","iv"])
    return {rid: g.set_index("tick").iv.to_dict() for rid,g in frame.groupby("run_id")}


def oracle(job):
    rid, h, window = job
    bot.AHEAD = h
    tape = future_iv()[rid]
    def diagnostic(t, base, announced):
        # Same full-horizon eligibility as the 3E interventions, no shortening near week end.
        if t not in tape or period(t) not in WINDOWS[window] or t%75+h >= 75 or t+h >= 299:
            return base
        return tape.get(t+h, base)
    result = replay((rid,3,"none"),diagnostic,data_dir=DATA)
    assert abs(result["other"]-result["pnl"]) < 1
    return dict(run_id=rid,horizon=h,window=window,oracle_pnl=result["pnl"])


def main():
    ids = splits()["validation"]
    menu = list(cases(json.loads((OUT/"screening.json").read_text())["choices"]))
    expected = pd.read_parquet(LOCAL/"replays.parquet").reset_index().set_index(KEY+["run_id"]).sort_index()
    assert len(menu)==31 and expected.index.is_unique and len(expected)==len(menu)*len(ids)
    rows = []
    with ProcessPoolExecutor(4) as pool:
        for i,case in enumerate(menu,1):
            group = list(pool.map(evaluate,[(rid,*case) for rid in ids]))
            actual = pd.DataFrame(group).set_index(KEY+["run_id"]).sort_index()
            prior = expected.loc[actual.index]
            np.testing.assert_allclose(actual.pnl,prior.pnl,atol=.01,rtol=0)
            np.testing.assert_array_equal(actual.applied,prior.applied)
            rows.extend(group)
            print(i,case,round(actual.pnl.mean()),flush=True)
            pd.DataFrame(rows).to_parquet(LOCAL/"finance.parquet",index=False)
    pd.DataFrame(rows).to_csv(OUT/"episodes.csv",index=False,float_format="%.8f")
    with ProcessPoolExecutor(4) as pool:
        rows = []
        for h in (3,5,1):
            for window in ("all","next14"):
                rows.extend(pool.map(oracle,[(rid,h,window) for rid in ids]))
                print("oracle",h,window,flush=True)
        pd.DataFrame(rows).to_csv(OUT/"oracle_diagnostics.csv",index=False,float_format="%.8f")


if __name__=="__main__":
    main()
