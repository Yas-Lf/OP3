"""Phase 3E only. Screen forecast substitution through the unmodified expert planner."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import numpy as np
import pandas as pd

from benchmark_v3 import ROOT, replay, bot
from profit_periods import DATA, ORIGINAL, OUT, LOCAL, period, splits

WINDOWS={
    "announcement":{"announcement"},
    "next14":{"reaction","secondary"},
    "first15":{"announcement","reaction","secondary"},
    "regular":{"regular"},
    "all":{"week1","announcement","reaction","secondary","regular"}
}


@lru_cache(None)
def signals(h):
    frame=pd.read_parquet(LOCAL/f"predictions{h}.parquet")
    assert set(frame.run_id)==set(splits()["validation"])
    assert "target" not in frame and not frame.duplicated(["run_id","tick"]).any()
    assert np.isfinite(frame.drop(columns="run_id")).all().all()
    return {rid:g.set_index("tick").to_dict("index") for rid,g in frame.groupby("run_id")}


def execute(job, observe=None):
    rid,h,model,window,alpha=job
    bot.AHEAD=h
    tape=signals(h)[rid]
    applied=0
    def update(t,curve,announced):
        nonlocal applied
        if t not in tape:
            return curve
        row=tape[t]
        assert abs(curve-row["curve"])<1e-9,(rid,t,curve,row["curve"])
        if not alpha or period(t) not in WINDOWS[window]:
            return curve
        applied+=1
        return curve+alpha*(row[model]-curve)
    outcome=replay((rid,3,"none"),update,data_dir=DATA,observe=observe)
    assert abs(outcome["other"]-outcome["pnl"])<1
    return outcome,applied


def simulate(job):
    rid,h,model,window,alpha=job
    outcome,applied=execute(job)
    return dict(run_id=rid,horizon=h,model=model,window=window,alpha=alpha,
                pnl=outcome["pnl"],applied=applied)


def cases(choices):
    for h in (5,1,3):
        choice=choices[str(h)]
        yield h,"curve","all",0
        if not choice["beats_curve"]:
            continue
        models=[choice["unified"],choice["specialized"]] if h==5 else [choice["leader"]]
        for model in models:
            for window in WINDOWS:
                yield h,model,window,1
            for window in ("first15","all"):
                yield h,model,window,.5


def main():
    ids=splits()["validation"]
    choices=json.loads((OUT/"screening.json").read_text())["choices"]
    original=pd.read_csv(OUT/"counterfactuals.csv").set_index("run_id").original
    summary=[]
    market=[]
    with ProcessPoolExecutor(4) as pool:
        for h,m,w,a in cases(choices):
            g=pd.DataFrame(pool.map(simulate,[(rid,h,m,w,a) for rid in ids])).set_index("run_id")
            assert sorted(g.index)==ids
            if not a:
                reference=g.pnl
                if h==5:
                    np.testing.assert_allclose(reference,original.loc[ids],atol=.01,rtol=0)
                else:
                    oracle=pd.read_csv(ROOT/"results/forecast_oracle/markets.csv")
                    prior=oracle[(oracle.horizon==h)&(oracle["mode"]=="curve")].set_index("run_id")
                    np.testing.assert_allclose(reference.loc[prior.index],prior.pnl,atol=.01,rtol=0)
            market.append(g)
            row=dict(horizon=h,model=m,window=w,alpha=a,mean_changes=g.applied.mean())
            for key,subset in (("expanded84",ids),("original53",ORIGINAL["validation"])):
                pnl=g.loc[subset,"pnl"]
                row[key]=pnl.mean()
                row[key+"_vs_curve"]=(pnl-reference.loc[subset]).mean()
            summary.append(row)
            print(h,m,w,a,round(row["expanded84"]),round(row["expanded84_vs_curve"]),flush=True)
            pd.DataFrame(summary).to_csv(OUT/"integration.csv",index=False,float_format="%.4f")
            pd.concat(market).to_parquet(LOCAL/"replays.parquet")


if __name__=="__main__":
    main()
