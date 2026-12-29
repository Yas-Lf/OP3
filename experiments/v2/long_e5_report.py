"""Summarize completed E5 evaluations with equal weight per training seed."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LOCAL = ROOT/"models/v2/long_e5/0.93"
OUT = ROOT/"results/long_e5"


def summarize():
    cfg = json.loads((LOCAL/"config.json").read_text())
    rows, diagnostics = [], []
    for t in cfg["targets"]:
        if not (LOCAL/f"{t}_gap.csv").exists():
            break
        d = pd.read_csv(LOCAL/f"{t}_episodes.csv")
        assert len(d)==4*2*11*53 and d.target.eq(t).all()
        assert np.isfinite(d.select_dtypes(include="number")).all().all()
        assert set(d.seed)==set(cfg["seeds"])
        assert set(d.split)=={"train","validation"}
        assert (d.holds+d.active==d.ticks).all()
        for (s,split,temp),g in d.groupby(["seed","split","temperature"]):
            assert set(g.repeat)==set(range(1 if temp==0 else 5))
            for _,r in g.groupby("repeat"):
                assert sorted(r.run_id)==sorted(cfg[split])
            rows.append(dict(target=t,seed=s,split=split,temperature=temp,
                pnl=g.pnl.mean(),median=g.pnl.median(),p10=g.pnl.quantile(.1),
                loss_pct=100*(g.pnl<0).mean(),fines=g.fines.mean(),
                costs=g.option_cost.mean()+g.rtm_cost.mean(),
                hold_pct=100*g.holds.sum()/g.ticks.sum(),
                orders_per_tick=g.orders.sum()/g.ticks.sum(),
                orders_per_active=g.orders.sum()/g.active.sum() if g.active.sum() else np.nan))
        for s in cfg["seeds"]:
            train = pd.read_csv(LOCAL/f"E5-{s}/training.csv")
            ix = train.index[train.market_ticks>=t][0]
            last = train.loc[ix]
            assert last.market_ticks < t+4096 and last.decisions==4096*(ix+1)
            metrics = ["entropy","normalized_entropy","approx_kl","value_loss","clip_fraction","explained_variance"]
            diagnostics.append(dict(target=t,seed=s,market_ticks=int(last.market_ticks),
                decisions=int(last.decisions),gradient_steps=int(last.gradient_steps),
                **train.loc[ix-24:ix,metrics].mean().to_dict()))
    if not rows:
        raise ValueError("No complete evaluations yet")
    OUT.mkdir(parents=True,exist_ok=True)
    runs = pd.DataFrame(rows)
    keys = ["target","temperature"]
    v = runs[runs.split=="validation"].groupby(keys)
    means = v.mean(numeric_only=True).drop(columns="seed")
    means["seed_sd"] = v.pnl.std()
    means["train_minus_validation"] = runs[runs.split=="train"].groupby(keys).pnl.mean()-means.pnl
    for name,frame in (("comparison",means.reset_index()),("seeds",runs),
                       ("diagnostics",pd.DataFrame(diagnostics))):
        frame.round(4).to_csv(OUT/f"{name}.csv",index=False)
    print(means[["pnl","seed_sd","hold_pct","train_minus_validation"]].tail(3).round(1).to_string())


if __name__=="__main__":
    summarize()
