"""Diagnostic look-ahead replay only. Never use oracle outputs to trade."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json

import numpy as np
import pandas as pd

from benchmark_v3 import bot, replay, ROOT
from op3_env import OPTIONS, load_data

OUT = ROOT/"results/forecast_oracle"
HORIZONS = (5,1,3,10,15,30)


@lru_cache(None)
def observations(rid):
    # Reconstruct the unfiltered common IV the expert observes at each tick.
    r = load_data()[rid]
    cols = [OPTIONS.index(name) for name in bot.OPTS]
    iv = np.full(300,np.nan)
    for t in np.flatnonzero(r.usable[:299]):
        spot = (r.ticks["rtm_bid"][t]+r.ticks["rtm_ask"][t])/2
        mid = (r.options["bid"][t,cols]+r.options["ask"][t,cols])/2
        strikes = bot.strike_vols(mid,spot,(bot.END-t)/bot.YEAR)
        if np.isfinite(strikes).any():
            iv[t] = np.nanmean(strikes)
    return iv


def region(t):
    if t < 75:
        return "week1"
    if t%75 == 0:
        return "boundary"
    return "early" if t%75 < 15 else "later"


def score(job):
    rid,h,mode = job
    bot.AHEAD = h
    iv = observations(rid)
    errors = []
    def forecast(t,base,announced):
        target = min(t+h,(t//75+1)*75-1)
        if target<=t or not np.isfinite(iv[target]):
            return base
        part = region(t)
        use = (mode=="oracle" or (mode=="early15" and part in ("boundary","early"))
               or (mode=="other" and part in ("week1","later")) or mode==part)
        errors.append((t,target,part,100*abs(base-iv[target]),use))
        return float(iv[target]) if use else base

    result = replay((rid,3,"none"),forecast)
    assert abs(result["pnl"]-result["other"])<1
    result.update(horizon=h,mode=mode,changed=sum(x[-1] for x in errors),
                  eligible=len(errors),mae=np.mean([x[3] for x in errors]))
    details=[]
    if mode=="curve":
        for part in ("week1","boundary","early","later"):
            subset=[x for x in errors if x[2]==part and x[1]-x[0]==h]
            details.append(dict(run_id=rid,horizon=h,region=part,n=len(subset),
                                mae=np.mean([x[3] for x in subset]) if subset else np.nan))
    return result,details


def announced_control(rid):
    # No oracle observations loaded or passed into this decision.
    bot.AHEAD = 5
    def current_news(t,base,announced):
        return announced if t in (75,150,225) else base
    return replay((rid,3,"none"),current_news)


def control(pool,ids,ref):
    frame=pd.DataFrame(pool.map(announced_control,ids))
    assert (frame.pnl-frame.other).abs().max()<1
    frame["gain"]=frame.pnl-frame.run_id.map(ref.pnl)
    frame.to_csv(OUT/"announced_control.csv",index=False)
    print(frame[["pnl","gain","fines","orders"]].mean(),(frame.gain>0).sum())


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-only",action="store_true")
    args=parser.parse_args()
    ids=json.loads((ROOT/"results/phase_1/manifest.json").read_text())["splits"]["validation"]
    assert len(set(ids))==len(ids)==53
    ref=pd.read_csv(ROOT/"results/benchmark_v3/plans_3_none.csv").set_index("run_id")
    assert sorted(ids)==sorted(ref.index)
    OUT.mkdir(exist_ok=True,parents=True)
    rows,details=[],[]
    with ProcessPoolExecutor(4) as pool:
        control(pool,ids,ref)
        if args.control_only:
            return
        for h in HORIZONS:
            modes=["curve","oracle"]
            if h==5:
                modes+=["early15","other","boundary","early"]
            for mode in modes:
                for row,stats in pool.map(score,[(rid,h,mode) for rid in ids]):
                    if mode=="curve" and h==5:
                        assert abs(row["pnl"]-ref.loc[row["run_id"],"pnl"])<.01
                    rows.append(row)
                    details.extend(stats)
                df=pd.DataFrame(rows)
                base=df[df["mode"]=="curve"].set_index(["run_id","horizon"]).pnl
                df["gain"]=df.pnl-df.set_index(["run_id","horizon"]).index.map(base).to_numpy()
                df["win"]=df.gain>0.01
                summary=df.groupby(["horizon","mode"],sort=False).agg(
                    pnl=("pnl","mean"),gain=("gain","mean"),median_gain=("gain","median"),
                    wins=("win","sum"),fines=("fines","mean"),orders=("orders","mean"),
                    changed=("changed","mean"),eligible=("eligible","mean"))
                print(summary.tail(1).round(1).to_string(),flush=True)
                df.to_csv(OUT/"markets.csv",index=False)
                summary.round(4).to_csv(OUT/"comparison.csv")
                pd.DataFrame(details).to_csv(OUT/"errors.csv",index=False)


if __name__=="__main__":
    main()
