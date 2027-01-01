"""Phase 3G. Independent source, clock, fit and replay checks. Run without -O."""
import hashlib
import importlib.metadata
import json
import platform
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import forecast_features as features
from benchmark_v3 import ROOT, bot
from forecast_features import dataset, history, HORIZONS
from forecast_train import EXCLUDE, FAMILIES, predict, sections
from op3_env import load_data, split_of
from profit_periods import LOCAL, DATA, OUT, splits


def check_clocks(full, d, h):
    """Reconstruct targets and matured errors by exact tick, independently of dataset()."""
    index = ["run_id","tick"]
    assert not full.duplicated(index).any()
    assert (full.tick<299).all()
    assert (d.tick+h<299).all() and (d.tick//75==(d.tick+h)//75).all()
    labels = full[index+["iv"]].rename(columns={"iv":"future"})
    labels.tick -= h
    old = full[index+[f"curve{h}"]].copy()
    old.tick += h
    pair = d.merge(labels,how="left",on=index).merge(old,how="left",on=index)
    np.testing.assert_allclose(pair.target,pair.future,equal_nan=True)
    expected = (pair.iv-pair[f"curve{h}"]).where(pair.tick%75>=h)
    np.testing.assert_allclose(pair.matured_error,expected,equal_nan=True)


def visible_news(frame):
    items,counts=features.lookup()
    tape=load_data(DATA)
    checked=0
    for rid,g in frame.groupby("run_id"):
        cnt=counts.loc[rid]
        announcements={}; ranges={}
        for rank,n in enumerate(items[rid],1):
            w=(n["tick"]+1)//75
            time=max(n["tick"],n["first_seen_tick"],cnt[cnt>=rank].index.min())
            assert n["seen_live"]
            if n["kind"]=="current_week":
                announcements[w]=(time,n["vol_low"])
            else:
                ranges[w+1]=(time,(n["vol_low"]+n["vol_high"])/2,n["vol_high"]-n["vol_low"])
        assert tape[rid].usable[g.tick].all()
        for wk,block in g.groupby(g.tick//75):
            t,av=announcements[wk]
            assert block.tick.min()>=t and np.allclose(block.av,av)
            if wk:
                ready,mid,width=ranges[wk]
                assert block.tick.min()>=ready
                np.testing.assert_allclose(block.previous_av,announcements[wk-1][1])
                np.testing.assert_allclose(block.prior_mid,mid)
                np.testing.assert_allclose(block.prior_width,width)
            else:
                assert block[["previous_av","prior_mid","prior_width"]].isna().all().all()
            checked+=len(block)
    return checked


def truncate(ids):
    """Physically remove future quotes and future news. Rotate cutoff across 84 markets."""
    tape=load_data(DATA)
    items,counts=features.lookup()
    cuts=(35,36,74,75,76,89,111,112,149,150,151,164,186,187,224,225,226,239,270,294,297)
    prefixes=[]
    for i,rid in enumerate(ids):
        t=cuts[i%len(cuts)]
        r=tape[rid]
        clip=lambda arrays:{k:v[:t+1].copy() for k,v in arrays.items()}
        sub=r._replace(usable=r.usable[:t+1],ticks=clip(r.ticks),options=clip(r.options))
        c=counts.loc[[(rid,x) for x in range(t+1) if (rid,x) in counts.index]]
        visible=[n for n in items[rid][:int(c.max())] if max(n["tick"],n["first_seen_tick"])<=t]
        with patch.object(features,"load_data",return_value={rid:sub}), \
             patch.object(features,"lookup",return_value=({rid:visible},c)):
            prefixes.append(history(features.build(rid)))
    return pd.concat(prefixes,ignore_index=True)


def audit_models(ids):
    train=pd.read_parquet(LOCAL/"train.parquet")
    valid=pd.read_parquet(LOCAL/"validation.parquet")
    cfg=json.loads((OUT/"screening.json").read_text())
    for part,frame in (("train",train),("validation",valid)):
        assert sorted(frame.run_id.unique())==ids[part]
    assert not set(ids["validation"]) & set(ids["train"])
    news_rows=visible_news(pd.concat([train,valid]))
    print("News and splits verified",news_rows,flush=True)
    prefixes=truncate(ids["validation"])
    print("Truncated inputs built",len(prefixes),flush=True)
    report={}
    for h in HORIZONS:
        labeled=dataset(train,h)
        d=dataset(valid,h)
        check_clocks(train,labeled,h)
        check_clocks(valid,d,h)
        train_h=labeled.dropna(subset=["target"])
        cols=cfg["features"]
        assert len(cols)==33 and set(cols)==set(d)-EXCLUDE
        pre=dataset(prefixes,h)
        keys=["run_id","tick"]
        signal=pd.read_parquet(LOCAL/f"predictions{h}.parquet")
        assert list(signal)==keys+["curve",*FAMILIES]
        pd.testing.assert_frame_equal(d[keys].reset_index(drop=True),signal[keys])
        full=d.set_index(keys).loc[pre.set_index(keys).index]
        np.testing.assert_allclose(pre[cols],full[cols],atol=1e-12,rtol=0,equal_nan=True)
        saved=signal.set_index(keys).loc[full.index]
        for family in FAMILIES:
            bundle=joblib.load(LOCAL/f"{h}_{family}.joblib")
            assert bundle["features"]==cols
            pred=np.full(len(pre),np.nan)
            for key,mask in sections(pre,family):
                if mask.any():
                    pred[mask]=bundle["models"][key].predict(pre.loc[mask,cols])
            np.testing.assert_allclose(np.maximum(.03,pre.curve+pred/100),saved[family],atol=1e-10,rtol=0)
            # Refit with only the training rows, checking with label-free validation inputs.
            again=predict(family,train_h,d.drop(columns="target"),cols)
            np.testing.assert_allclose(again,signal[family],rtol=0,atol=1e-8)
            print("refit",h,family,flush=True)
        report[h]=dict(labels=len(train_h),validation_inputs=len(d),prefix_inputs=len(pre),
                       missing_future_kept=int(d.target.isna().sum()))
    return dict(visible_news_rows=news_rows,markets_truncated=len(ids["validation"]),
                families_checked=list(FAMILIES),horizons=report)


def check_replay(ids):
    table=pd.read_csv(OUT/"episodes.csv")
    assert len(table)==31*84 and np.isfinite(table.select_dtypes("number")).all().all()
    for _,group in table.groupby(["horizon","model","window","alpha"]):
        assert sorted(group.run_id)==ids
    original=pd.read_csv(OUT/"counterfactuals.csv").set_index("run_id").original
    base=table[(table.alpha==0)&(table.horizon==5)].set_index("run_id")
    np.testing.assert_allclose(original,base.loc[original.index,"pnl"],rtol=0,atol=.01)
    assert base.applied.eq(0).all()
    assert table.reconciliation.max()<1
    return dict(replays=len(table),largest_engine_difference=float(table.reconciliation.max()),
                zero_correction_max_difference=float((base.pnl-original).abs().max()))


def main():
    if not __debug__:
        raise RuntimeError("Audit requires enabled assertions")
    ids=splits()
    manifest=json.loads((OUT/"screening.json").read_text())
    assert all(split_of(r)==k for k,v in ids.items() for r in v)
    outer=set(ids["train"])
    inner=set(np.random.default_rng(42).choice(sorted(outer),67,replace=False))
    assert len(outer-inner)==269 and inner<=outer
    report=dict(train=336,validation=84,reserved=78,inner=67,
                features=len(manifest["features"]),python=platform.python_version(),
                packages={k:importlib.metadata.version(k) for k in
                          ("scikit-learn","pandas","numpy","scipy","pyarrow","joblib","threadpoolctl")})
    with threadpool_limits(limits=1):
        report.update(audit_models(ids))
    (LOCAL/"audit_inputs.json").write_text(json.dumps(report,indent=2)+"\n")


def finish():
    report=json.loads((LOCAL/"audit_inputs.json").read_text())
    report.update(check_replay(splits()["validation"]))
    paths=[DATA/f"{name}.parquet" for name in ("runs","ticks","news","options")]
    paths.extend([ROOT/"algorithm/op3sim/data/runs.npz",
                  ROOT/"algorithm/op3sim/engine.py",
                  ROOT/"experiments/expert/op3_bot_v3.py"])
    paths.extend(sorted((ROOT/"experiments/forecasting").glob("*.py")))
    paths.extend([ROOT/"experiments/expert/benchmark_v3.py",ROOT/"environment/op3_env.py"])
    report["sha256"]={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    (OUT/"audit.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step",choices=("inputs","finish","both"),default="both")
    option=parser.parse_args().step
    if option!="finish":
        main()
    if option!="inputs":
        finish()
