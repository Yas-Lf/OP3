"""Phases 3C–D. Choose candidate families by simulation inside training, then refit."""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits

from forecast_features import HORIZONS, dataset
from profit_periods import LOCAL, OUT, ORIGINAL, splits

FAMILIES=("ridge","trees","mlp","special_ridge","special_trees")
EXCLUDE={"target","period","tick","run_id"}


def estimator(name):
    if name=="trees":
        return HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,min_samples_leaf=20,
            learning_rate=.07,l2_regularization=2.,early_stopping=False,random_state=42)
    model=Ridge(alpha=20.) if name=="ridge" else MLPRegressor(
        hidden_layer_sizes=(32,16),batch_size=256,max_iter=40,alpha=.01,random_state=42)
    return make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),StandardScaler(),model)


def sections(d,family):
    if not family.startswith("special_"):
        return [("all",np.ones(len(d),dtype=bool))]
    return [(name,d.period.isin(periods).to_numpy()) for name,periods in
            (("news",["announcement"]),("reaction",["reaction","secondary"]),("normal",["week1","regular"]))]


def predict(family,train,check,cols,save=None):
    fitted={}
    out=np.full(len(check),np.nan)
    for (key,fit),(key2,test) in zip(sections(train,family),sections(check,family)):
        assert key==key2
        d=train.loc[fit]
        model=estimator(family.split("_")[-1])
        model.fit(d[cols],100*(d.target-d.curve))
        out[test]=model.predict(check.loc[test,cols])
        fitted[key]=model
    assert np.isfinite(out).all()
    if save:
        joblib.dump(dict(models=fitted,features=cols),save)
    return np.maximum(.03,check.curve.to_numpy()+out/100)


def metrics(d,pred):
    error=100*(pred-d.target)
    return dict(n=len(d),mae=error.abs().mean(),rmse=np.sqrt(np.mean(error**2)),bias=error.mean(),
                p90=error.abs().quantile(.9),
                direction_pct=100*np.mean(np.sign(pred-d.iv)==np.sign(d.target-d.iv)))


def results(frame,h,cols,label):
    rows=[]
    for key,g in [("all",frame),*frame.groupby("period")]:
        for col in cols:
            rows.append(dict(cohort=label,horizon=h,period=key,model=col,**metrics(g,g[col])))
    return rows


def main():
    ids=splits()
    train=pd.read_parquet(LOCAL/"train.parquet")
    valid=pd.read_parquet(LOCAL/"validation.parquet")
    assert set(train.run_id)==set(ids["train"]) and set(valid.run_id)==set(ids["validation"])
    check=set(np.random.default_rng(42).choice(ids["train"],67,replace=False))
    reports,screen=[],[]
    choices={}
    for h in (5,1,3):
        tr=dataset(train,h).dropna(subset=["target"])
        va=dataset(valid,h)
        cols=[c for c in tr if c not in EXCLUDE]
        assert len(cols)==len(set(cols)) and "target" not in cols
        held=tr[tr.run_id.isin(check)].copy()
        fit=tr[~tr.run_id.isin(check)]
        for family in FAMILIES:
            held[family]=predict(family,fit,held,cols)
        screening=pd.DataFrame(results(held,h,["curve",*FAMILIES],"inner67"))
        screen.extend(screening.to_dict("records"))
        scores=screening[screening.period!="all"].groupby("model").mae.mean()
        choices[h]=dict(unified=scores.loc[list(FAMILIES[:3])].idxmin(),
                        specialized=scores.loc[list(FAMILIES[3:])].idxmin(),
                        leader=scores.loc[list(FAMILIES)].idxmin(),
                        beats_curve=bool(scores.loc[list(FAMILIES)].min()<scores.curve))
        print(h,choices[h],scores.to_dict(),flush=True)
        for family in FAMILIES:
            va[family]=predict(family,tr,va,cols,LOCAL/f"{h}_{family}.joblib")
        # No future labels or availability flags in the replay table.
        va[["run_id","tick","curve",*FAMILIES]].to_parquet(LOCAL/f"predictions{h}.parquet",index=False)
        for cohort,subset in (("expanded84",va),("original53",va[va.run_id.isin(ORIGINAL["validation"])])):
            reports.extend(results(subset.dropna(subset=["target"]),h,["curve","iv","av",*FAMILIES],cohort))
        pd.DataFrame(screen+reports).to_csv(OUT/"forecast_errors.csv",index=False,float_format="%.6f")
        (OUT/"screening.json").write_text(json.dumps(dict(features=cols,choices=choices),indent=2)+"\n")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
