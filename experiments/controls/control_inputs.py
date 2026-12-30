"""Frozen Phase 3 validation forecasts plus a separate market-level training screen."""
import json
from functools import lru_cache

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from benchmark_v3 import ROOT, inputs, bot
from forecast_features import dataset
from forecast_train import metrics, predict
from profit_periods import DATA, LOCAL, OUT, splits

DEST = ROOT/"results/controls/diagnostics"
H = (1, 3, 5)
CACHE = LOCAL/"control_signals.parquet"


def cohorts():
    ids = splits()
    screen = sorted(np.random.default_rng(42).choice(ids["train"], 67, replace=False).tolist())
    return {"screen":screen, "validation":ids["validation"]}


def prepare():
    """The screening markets never contribute to their own forecast fit."""
    tr = pd.read_parquet(LOCAL/"train.parquet")
    va = pd.read_parquet(LOCAL/"validation.parquet")
    ids = cohorts()
    assert sorted(tr.run_id.unique()) == splits()["train"]
    assert sorted(va.run_id.unique()) == ids["validation"]
    keys = ["run_id","tick"]
    frame = pd.concat([tr[tr.run_id.isin(ids["screen"])],va])[keys+["iv"]]
    features = json.loads((OUT/"screening.json").read_text())["features"]
    assert "target" not in features
    with threadpool_limits(limits=1):
        for h in H:
            d = dataset(tr,h)
            test = d.run_id.isin(ids["screen"])
            fit = d[~test].dropna(subset=["target"])
            check = d[test].drop(columns="target")
            assert fit.run_id.nunique()==269
            pred = check[keys].copy()
            pred["mlp"] = predict("mlp",fit,check,features)
            valid = pd.read_parquet(LOCAL/f"predictions{h}.parquet",columns=keys+["mlp"])
            assert sorted(valid.run_id.unique())==ids["validation"]
            both = pd.concat([pred,valid])
            assert np.isfinite(both.mlp).all()
            frame = frame.merge(both.rename(columns={"mlp":f"m{h}"}),on=keys,how="left",validate="1:1")
            print("Ready",h,flush=True)
    audit_screen(frame,tr)
    frame.to_parquet(CACHE,index=False)


def audit_screen(frame,tr):
    """After predictions are frozen, compare their scores with the Phase 3 archive."""
    ref = pd.read_csv(OUT/"forecast_errors.csv")
    ref = ref[(ref.cohort=="inner67") & (ref.period=="all") & (ref.model=="mlp")].set_index("horizon")
    for h in H:
        targets = dataset(tr,h).dropna(subset=["target"])
        joined = targets.merge(frame[["run_id","tick",f"m{h}"]],on=["run_id","tick"],validate="1:1")
        assert joined.run_id.nunique()==67
        result = metrics(joined,joined[f"m{h}"])
        np.testing.assert_allclose(list(result.values()),ref.loc[h,list(result)].to_numpy(float),
                                   atol=1e-6,rtol=0)


@lru_cache(None)
def source():
    records, news, counts = inputs(DATA)
    signals = pd.read_parquet(CACHE)
    assert set(signals.columns)=={"run_id","tick","iv","m1","m3","m5"}
    return records, news, counts, {rid:g.set_index("tick").to_dict("index")
                                   for rid,g in signals.groupby("run_id")}


def market(rid):
    """Portfolio-independent live snapshots. Model history is updated once per available tick."""
    records, news, counts, signals = source()
    run = records.load(records.ids.index(rid))
    counts = counts.loc[rid].to_dict()
    news = news[news.run_id==rid].rename(columns={"stamped_tick":"tick"}).to_dict("records")
    seen, known, tape = 0, {}, {}
    model = bot.Model()
    bot.AHEAD = 3
    from algorithm.op3sim.engine import Sim
    sim = Sim(run)
    for t in range(299):
        if sim.tradable:
            while seen < min(len(news),counts.get(t,0)):
                n = news[seen]
                if max(n["tick"],n["first_seen_tick"])>t:
                    break
                assert n["seen_live"]
                bot.read_news([n],known)
                seen += 1
            sec = {}
            for k in ["RTM"]+bot.OPTS:
                q = sim.quote(k)
                sec[k] = dict(bid=q.bid,ask=q.ask,trading_fee=.01 if k=="RTM" else 1.,position=0)
            snap = bot.snapshot(sec)
            if known and snap is not None:
                base, own = model.update(t,snap[0],snap[2],known)
                row = signals[rid].get(t,{})
                forecasts = {}
                for h in H:
                    curve = base
                    if t%75 and model.gap is not None:
                        then = min(t+h, t//75*75+74)
                        curve = max(.03, model.ann+model.gap*bot.gap_left(then)/bot.gap_left(t))
                    if h==3:
                        assert abs(curve-base)<1e-9
                    mlp = row.get(f"m{h}",np.nan)
                    forecasts[h] = mlp if t>=75 and 1<=t%75<=14 and np.isfinite(mlp) else curve
                # A forecast cannot be scored until the corresponding observation arrives.
                error = np.nan
                if t%75>=3 and t-3 in tape and "iv" in row:
                    error = abs(row["iv"]-tape[t-3]["forecasts"][3])*100
                tape[t] = dict(sec=sec, snap=snap[:5], forecasts=forecasts, own=own,
                               error=error, iv=row.get("iv",np.nan))
        sim._advance()
    return run,tape
