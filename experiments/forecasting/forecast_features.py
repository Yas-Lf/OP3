"""Causal expert residual inputs. Join future observations only after feature construction."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
import pandas as pd
from benchmark_v3 import bot, inputs
from op3_env import load_data, OPTIONS
from profit_periods import DATA, LOCAL, OUT, splits, period

HORIZONS=(1,3,5)
COLUMNS=[OPTIONS.index(k) for k in bot.OPTS]


@lru_cache(None)
def lookup():
    _,news,counts=inputs(DATA)
    items={rid:g.rename(columns={"stamped_tick":"tick"}).to_dict("records")
           for rid,g in news.groupby("run_id")}
    return items,counts


def build(rid, stop=299):
    r=load_data(DATA)[rid]
    items,counts=lookup()
    counts=counts.loc[rid].to_dict()
    model=bot.Model()
    bot.AHEAD=5
    seen=0
    var,ann,ranges,initial={},{},{},{}
    rows=[]
    for tick in np.flatnonzero(r.usable[:stop]):
        t=int(tick)
        wk,age=divmod(t,75)
        while seen<counts.get(t,0):
            n=items[rid][seen]
            if max(n["tick"],n["first_seen_tick"])>t:
                break
            assert n["seen_live"]
            bot.read_news([n],var)
            w=(n["tick"]+1)//75
            if n["kind"]=="current_week":
                ann[w]=n["vol_low"]
            else:
                ranges[w+1]=(n["vol_low"],n["vol_high"])
            seen+=1
        if not var:
            continue
        S=(r.ticks["rtm_bid"][t]+r.ticks["rtm_ask"][t])/2
        ask=r.options["ask"][t,COLUMNS]
        bid=r.options["bid"][t,COLUMNS]
        mid=(ask+bid)/2
        k=bot.strike_vols(mid,S,(bot.END-t)/bot.YEAR)
        base5,_=model.update(t,S,mid,var)
        good=k[np.isfinite(k)]
        if not len(good):
            continue
        iv=good.mean()
        av=model.ann
        assert np.isclose(av,ann[wk])
        gap=iv-av
        initial.setdefault(wk,gap)
        prev=ann.get(wk-1,np.nan)
        low,high=ranges.get(wk,(np.nan,np.nan))
        center=(low+high)/2
        row=dict(run_id=rid,tick=t,period=period(t),iv=iv,av=av,gap=gap,abs_gap=abs(gap),
                 previous_av=prev,change_av=av-prev,initial_gap=initial[wk],week=wk+1,
                 elapsed=age,to_news=75-age if wk<3 else np.nan,remaining=299-t,
                 prior_mid=center,prior_width=high-low,surprise=av-center,
                 spot=S,spread=(ask-bid).mean(),dispersion=good.std(),reliable=len(good),
                 announcement=int(t>0 and age==0))
        for h in HORIZONS:
            then=min(t+h,75*wk+74)
            curve=base5 if age==0 else max(.03,av+model.gap*bot.gap_left(then)/bot.gap_left(t))
            if h==5:
                assert abs(curve-base5)<1e-10
            row[f"curve{h}"]=curve
        rows.append(row)
    return pd.DataFrame(rows)


def history(df):
    # Explicit tick lookups avoid silently replacing one-tick lags by longer ones across gaps.
    df=df.set_index("tick").reindex(range(299))
    for h in HORIZONS:
        df[f"iv_change{h}"]=df.iv.diff(h)
        df[f"spot_change{h}"]=df.spot.diff(h)
    df["gap_change"]=df.gap.diff()
    df["speed"]=df.gap.diff(3)/3
    df["acceleration"]=df.iv.diff().diff()
    df["iv_std"]=df.iv.rolling(5).std()
    df["realized"]=np.log(df.spot).diff().rolling(5).std()
    return df.dropna(subset=["iv"]).reset_index()


def dataset(frame,h):
    """Retain predictable rows even when the label later turns out to be missing."""
    df=frame.drop(columns=[f"curve{k}" for k in HORIZONS if k!=h]).rename(
        columns={f"curve{h}":"curve"}).copy()
    df["expected"]=df.curve-df.iv
    keys=pd.MultiIndex.from_frame(df[["run_id","tick"]])
    series=df.set_index(["run_id","tick"])
    assert keys.is_unique
    old=series.curve.reindex(pd.MultiIndex.from_arrays([df.run_id,df.tick-h])).to_numpy()
    df["matured_error"]=np.where(df.elapsed>=h,df.iv-old,np.nan)
    # Eligibility here depends only on the public clock, never on future quote availability.
    ok=(df.elapsed+h<75)&(df.tick+h<299)
    df=df[ok].copy()
    df["target"]=series.iv.reindex(pd.MultiIndex.from_arrays([df.run_id,df.tick+h])).to_numpy()
    return df


if __name__=="__main__":
    parts=splits()
    LOCAL.mkdir(exist_ok=True,parents=True)
    OUT.mkdir(exist_ok=True,parents=True)
    records=[]
    with ProcessPoolExecutor(4) as pool:
        for split,ids in parts.items():
            frames=[]
            for i,df in enumerate(pool.map(build,ids)):
                frames.append(history(df))
                if i%50==0:
                    print(split,i,flush=True)
            full=pd.concat(frames,ignore_index=True)
            assert set(full.run_id)==set(ids)
            full.to_parquet(LOCAL/f"{split}.parquet",index=False)
            for h in HORIZONS:
                d=dataset(full,h)
                for key,g in d.groupby("period"):
                    records.append(dict(split=split,horizon=h,period=key,runs=g.run_id.nunique(),
                                        decisions=len(g),labeled=g.target.count()))
    pd.DataFrame(records).to_csv(OUT/"coverage.csv",index=False)
