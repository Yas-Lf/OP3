"""Phase 3A. Attribute marked P&L to intervals and remove trading windows in separate runs."""
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
import pandas as pd

from benchmark_v3 import ROOT, bot, replay
from op3_env import DATA_DIR, split_of, MULTIPLIER, OPTION_FEE, RTM_FEE

DATA = DATA_DIR.parent/"expanded"
OUT = ROOT/"results/forecasting/diagnostics"
LOCAL = ROOT/"models/forecasting"
ORIGINAL = json.loads((ROOT/"results/phase_1/manifest.json").read_text())["splits"]
BLOCK = {"original": (), "no_announcement": ("announcement",),
         "no_first15": ("announcement","reaction","secondary"), "no_regular": ("regular",)}


def splits():
    runs = pd.read_parquet(DATA/"runs.parquet")
    assert runs.run_id.is_unique and set(runs.quality) <= {"complete","minor_gaps"}
    parts = {}
    for key,n in zip(("train","validation","test"),(336,84,78)):
        ids = sorted(i for i in runs.run_id if split_of(i)==key)
        assert len(ids)==n and set(ORIGINAL[key]) <= set(ids)
        if key != "test":
            parts[key]=ids
    return parts


def period(t):
    if t==299:
        return "settlement"
    if t<75:
        return "week1"
    age=t%75
    return "announcement" if age==0 else "reaction" if age<=5 else "secondary" if age<=14 else "regular"


def hedge_only(t,sec,snap,vols):
    """Minimize the expert's RTM objective with option inventory fixed.

    A convex piecewise-linear cost has a minimum at a kink or a limit.
    """
    S,rs,_,_,_,x,rtm=snap
    delta=bot.bs(S,bot.STRIKE,(bot.END-t)/bot.YEAR,vols[1],bot.CALL)[1]
    exposure=100*delta@x
    drift=.1*np.sign(50-S)*max(0,abs(S-50)-2)
    def cost(end):
        q=end-rtm
        return abs(q)*(rs/2+.01)-drift*q+(3*bot.FINE+1)*max(0,abs(end+exposure)-bot.BAND)
    choices=[rtm,-bot.RTM_MAX,bot.RTM_MAX]
    for kink in (-exposure-bot.BAND,-exposure+bot.BAND):
        choices.extend(int(z) for z in (np.floor(kink),np.ceil(kink)) if abs(z)<=bot.RTM_MAX)
    end=min(choices,key=cost)
    q=end-rtm
    orders=[]
    while q:
        size=max(-bot.RTM_CLIP,min(bot.RTM_CLIP,q))
        orders.append(("RTM",size,None))
        q-=size
    return [orders] if orders else [],end+exposure


def ledger(rid, rows):
    def observe(start,end,info,fills):
        t=start["tick"]
        q=info["option_positions"]
        shares=info["rtm_position"]
        opt=stock=fees=spread=0.
        contracts=0
        for k,n in fills:
            rtm=k=="RTM"
            quote=start["rtm"] if rtm else start["options"][k]
            fees+=abs(n)*(RTM_FEE if rtm else OPTION_FEE)
            spread+=n*(quote["ask" if n>0 else "bid"]-quote["mid"])*(1 if rtm else MULTIPLIER)
            if not rtm:
                contracts+=abs(n)
        spot=end["rtm"]["last" if t==299 else "mid"]
        stock=shares*(spot-start["rtm"]["mid"])
        for k,n in q.items():
            mark=end["options"][k]["mid"]
            if t==299:
                mark=max(0,(spot-int(k[3:-1]))*(1 if k.endswith("C") else -1))
            opt+=n*MULTIPLIER*(mark-start["options"][k]["mid"])
        pnl=end["account"]["nlv"]-start["account"]["nlv"]
        assert abs(pnl-(stock+opt-fees-spread-info["delta_fine"]))<1e-5
        rows.append(dict(run_id=rid,tick=t,period=period(t),pnl=pnl,option_move=opt,rtm_move=stock,
                         fees=fees,spread=spread,fines=info["delta_fine"],contracts=contracts,
                         gross=sum(map(abs,q.values())),delta=abs(info["portfolio_delta"]),
                         vega=abs(info["portfolio_vega"])))
    return observe


def run(job):
    rid,mode=job
    rows=[]
    def plan(t,*args):
        return (hedge_only if period(t) in BLOCK[mode] else bot.plan)(t,*args)

    result=replay((rid,3,"none"),data_dir=DATA,planner=plan,observe=ledger(rid,rows) if mode=="original" else None)
    assert abs(result["other"]-result["pnl"])<1
    if rows:
        assert abs(sum(r["pnl"] for r in rows)-result["pnl"])<1e-5
    return dict(run_id=rid,mode=mode,pnl=result["pnl"]),rows


def summarize(ticks):
    ticks["segment"]=ticks.period.ne(ticks.period.shift()).cumsum()
    def drawdown(s):
        path=np.r_[0,s.cumsum()]
        return (np.maximum.accumulate(path)-path).max()
    dd=ticks.groupby(["run_id","period","segment"]).pnl.apply(drawdown)
    result=[]
    for key,g in ticks.groupby("period",sort=False):
        totals=g.groupby("run_id")[["pnl","option_move","rtm_move","fees","spread","fines","contracts"]].sum()
        result.append(dict(period=key,**totals.mean().to_dict(),pct=100*g.pnl.sum()/ticks.pnl.sum(),
            per_tick=g.pnl.mean(),mean_max_drawdown=dd.xs(key,level="period").groupby(level=0).max().mean(),
            **g[["gross","delta","vega"]].mean().to_dict()))
    return pd.DataFrame(result)


if __name__=="__main__":
    ids=splits()["validation"]
    OUT.mkdir(exist_ok=True,parents=True)
    LOCAL.mkdir(exist_ok=True,parents=True)
    results=[]
    with ProcessPoolExecutor(4) as pool:
        for mode in BLOCK:
            ticks=[]
            for row,lines in pool.map(run,[(rid,mode) for rid in ids]):
                results.append(row)
                ticks.extend(lines)
            if ticks:
                data=pd.DataFrame(ticks)
                data.to_parquet(LOCAL/"ticks.parquet",index=False)
                summarize(data).to_csv(OUT/"periods.csv",index=False,float_format="%.5f")
                summarize(data[data.run_id.isin(ORIGINAL["validation"])].copy()).to_csv(
                    OUT/"periods_original53.csv",index=False,float_format="%.5f")
            table=pd.DataFrame(results).pivot(index="run_id",columns="mode",values="pnl")
            ref=pd.read_csv(ROOT/"results/benchmark_v3/plans_3_none.csv").set_index("run_id")
            np.testing.assert_allclose(table.loc[ref.index,"original"],ref.pnl,atol=.01,rtol=0)
            table.to_csv(OUT/"counterfactuals.csv")
            print(table.mean(),flush=True)
