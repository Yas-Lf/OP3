"""Compare 250K E5 validation with paired seeds, markets and sampling draws."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[2]
LOCAL = BASE/"models/v2/long_e5"
OUT = BASE/"results/lower_lambda"
KEYS = ["seed","split","temperature","repeat","run_id"]


def read(lam):
    path = LOCAL/str(lam)
    cfg = json.loads((path/"config.json").read_text())
    assert cfg["params"].pop("gae_lambda")==lam
    assert cfg.pop("targets")[:2]==[100000,250000]
    d = pd.read_csv(path/"250000_episodes.csv")
    assert len(d)==4664 and d.target.eq(250000).all() and d.arm.eq("E5").all()
    assert np.isfinite(d.select_dtypes("number")).all().all()
    assert (d.holds+d.active==d.ticks).all() and (d.orders<=10*d.active).all()
    for (seed,split,temp,r),g in d.groupby(KEYS[:-1]):
        assert seed in cfg["seeds"] and sorted(g.run_id)==sorted(cfg[split])
        assert temp in (0,.5,1) and r in range(5 if temp else 1)
    return cfg,d.set_index(KEYS,verify_integrity=True).sort_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extended",action="store_true",help="Compare lower values against 0.85")
    extended = parser.parse_args().extended
    candidates = (.85,.8,.7,.6,.5,.3) if extended else (.93,.9,.85,.8)
    output = OUT.with_name("lambda_extended") if extended else OUT
    config,ref = read(candidates[0])
    rows = []
    for lam in candidates:
        if not (LOCAL/str(lam)/"250000_gap.csv").exists():
            continue
        cfg,d = read(lam)
        assert cfg==config and d.index.equals(ref.index) and d.ticks.equals(ref.ticks)
        d["delta"] = d.pnl-ref.pnl
        for (seed,temp),g in d.reset_index().groupby(["seed","temperature"]):
            v = g[g.split=="validation"]
            log = pd.read_csv(LOCAL/str(lam)/f"E5-{seed}/training.csv")
            last = log[log.market_ticks>=250000].iloc[0]
            assert last.market_ticks<254096
            rows.append(dict(gae_lambda=lam,temperature=temp,seed=seed,pnl=v.pnl.mean(),
                delta=v.delta.mean(),p10=v.pnl.quantile(.1),loss_pct=100*(v.pnl<0).mean(),
                costs=(v.option_cost+v.rtm_cost).mean(),fines=v.fines.mean(),
                hold_pct=100*v.holds.sum()/v.ticks.sum(),orders_per_tick=v.orders.sum()/v.ticks.sum(),
                orders_per_active=v.orders.sum()/v.active.sum() if v.active.sum() else np.nan,
                train_gap=g[g.split=="train"].pnl.mean()-v.pnl.mean(),
                ticks=int(last.market_ticks),decisions=int(last.decisions)))
    runs = pd.DataFrame(rows)
    groups = runs.groupby(["gae_lambda","temperature"],sort=False)
    summary = groups.mean().drop(columns="seed")
    summary["seed_sd"] = groups.pnl.std()
    summary["wins_vs_reference"] = groups.delta.apply(lambda x:(x>0).sum())
    output.mkdir(exist_ok=True,parents=True)
    runs.round(4).to_csv(output/"seeds.csv",index=False)
    summary.round(4).to_csv(output/"comparison.csv")
    print(summary[["pnl","seed_sd","p10","hold_pct","fines","wins_vs_reference"]].round(1).to_string())


if __name__=="__main__":
    main()
