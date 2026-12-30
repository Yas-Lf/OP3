"""Phase 4. Separate market dynamics, mark-based diagnostics and full policy returns."""
import argparse
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from forecast_features import COLUMNS, dataset
from forecast_report import paired, simultaneous, weights
from forecast_train import predict
from op3_env import load_data
from profit_periods import DATA, LOCAL, OUT, ORIGINAL, splits
from switch_replay import EXPORT, MODES, bot, rotation, positive_pair

EARLY = (4, 14)
LATE = (15, 69)


def write(name, rows):
    pd.DataFrame(rows).to_csv(EXPORT/f"{name}.csv", index=False, float_format="%.7f")


def paths(frame):
    g = frame[frame.week > 1].pivot(index=["run_id","week"], columns="elapsed", values="gap")
    return 100*g.reindex(columns=range(75))


def changes(g, lag):
    # One-tick separation in the sensitivity check removes a shared noisy midpoint.
    rows = []
    for t in range(4+lag, 70):
        rows.append(pd.DataFrame(dict(age=t, gap=g[t], band=np.floor(g[t]),
                        recent=g[t-3-lag].abs()-g[t-lag].abs(),
                        future=g[t].abs()-g[t+3].abs())))
    return pd.concat(rows).reset_index()


def interval(d, ids):
    """Cluster overlapping observations and weeks by market. Ratio of totals per draw."""
    counts = d.groupby("run_id").future.agg(["sum","count"]).reindex(ids,fill_value=0)
    w = weights(len(ids))
    totals = np.einsum("bi,ij->bj", w, counts.to_numpy())
    assert (totals[:,1] > 0).all()
    return totals[:,0]/totals[:,1]


def dynamics(train, valid, ids):
    tr, va = paths(train), paths(valid)
    shape, quartiles, peaks = [], [], []
    for label, g in [("train",tr), ("validation",va)]:
        for t in range(1,72,3):
            step = (g[t].abs()-g[t+3].abs()).dropna()
            shape.append(dict(split=label, start=t, n=len(step), mean=step.mean(),
                              median=step.median(), p10=step.quantile(.1), p90=step.quantile(.9)))
        early = g[[1,4,7,10,13,16]].dropna().abs().to_numpy()
        speeds = -np.diff(early,axis=1)
        peak = speeds.argmax(axis=1)
        strict = sum(all(np.diff(s[:i+1])>0) and all(np.diff(s[i:])<0)
                     and i in (1,2,3) and min(s)>0 for s,i in zip(speeds,peak))
        peaks.append(dict(split=label, weeks=len(early), strict=strict,
                          **{f"peak_{1+3*i}":int(sum(peak==i)) for i in range(5)}))
    write("shapes",peaks)
    write("trajectory",shape)
    for lag in (0,1):
        fit, check = changes(tr, lag), changes(va, lag)
        keys = ["age","band"]
        groups = fit.groupby(keys).recent
        cuts = groups.quantile([.25,.5,.75]).unstack().loc[groups.count()>=10]
        check = check.join(cuts,on=keys).dropna()
        check["quartile"] = 1+(check.recent.to_numpy()[:,None] >
                                check[[.25,.5,.75]].to_numpy()).sum(axis=1)
        for name,(start,stop) in [("early",EARLY),("late",LATE)]:
            d = check[check.age.between(start,stop)]
            diff = interval(d[d.quartile==4],ids)-interval(d[d.quartile==1],ids)
            low, high = np.quantile(diff,[.025,.975])
            for q,b in d.groupby("quartile"):
                quartiles.append(dict(period=name, separation=lag, quartile=q, n=len(b),
                    runs=b.run_id.nunique(), recent=b.recent.mean(), future=b.future.mean(),
                    shrinks=(b.future>0).mean(), fast_minus_slow_low=low, fast_minus_slow_high=high))
    write("momentum",quartiles)


def ablation(train, valid, ids):
    """Matched Phase 3 refit excluding explicit recent IV trajectory summaries."""
    features = json.loads((OUT/"screening.json").read_text())["features"]
    omit = {"speed","acceleration","gap_change","iv_std","iv_change1","iv_change3","iv_change5"}
    assert omit <= set(features)
    fit = dataset(train,3).dropna(subset=["target"])
    va = dataset(valid,3).dropna(subset=["target"])
    pred = pd.read_parquet(LOCAL/"predictions3.parquet",columns=["run_id","tick","mlp"])
    va = va.merge(pred,on=["run_id","tick"],validate="one_to_one")
    va["reduced"] = predict("mlp",fit,va,[c for c in features if c not in omit])
    assert np.isfinite(va[["reduced","mlp","curve","target"]].to_numpy()).all()
    rows = []
    for name,(start,stop) in [("early",EARLY),("late",LATE)]:
        s = va[(va.week>1)&va.elapsed.between(start,stop)]
        errors = s[["reduced","mlp","curve"]].sub(s.target,axis=0).abs()*100
        by_run = errors.groupby(s.run_id).mean().loc[ids]
        diff = (by_run.reduced-by_run.mlp).values
        lower,upper = np.quantile(np.einsum("bi,i->b",weights(len(ids)),diff), [.025,.975])
        rows.append(dict(period=name, **by_run.mean().to_dict(), gain=diff.mean(),
                         ci_low=lower, ci_high=upper))
    write("forecast_check",rows)


def option_study(valid, ids):
    plans = pd.read_parquet(LOCAL/"rotations.parquet")
    assert sorted(plans.run_id.unique()) == ids
    # Match the actual Phase 3 valuation, excluding RTM drift and exit allowances.
    events, persistence, pairs = [], [], []
    gap = valid.set_index(["run_id","tick"]).gap
    for rid, data in plans.groupby("run_id"):
        r = load_data(DATA)[rid]
        tape = {}
        for row in data.to_dict("records"):
            t = row["tick"]
            if t < 75 or not 1 <= t%75 <= 74:
                continue
            spot = (r.ticks["rtm_bid"][t]+r.ticks["rtm_ask"][t])/2
            bid,ask = [r.options[k][t,COLUMNS] for k in ("bid","ask")]
            fair = bot.bs(spot,bot.STRIKE,(300-t)/bot.YEAR,row["forecast"],bot.CALL)[0]
            edge = 100*(fair-(bid+ask)/2)
            cost = 50*(ask-bid)+1
            tape[t] = edge, cost, row
        for t,(edge,cost,row) in tape.items():
            age = t%75
            if not 4 <= age <= 69:
                continue
            period = "early" if age <= 14 else "late"
            start = np.array([row[k] for k in bot.OPTS])
            end = np.array([row["end"+k] for k in bot.OPTS])
            v = np.array([row["v"+k] for k in bot.OPTS])
            size, removed, added = rotation(start,end)
            direction = -np.sign(gap.get((rid,t),np.nan))
            switch = size>=100 and np.isfinite(direction)
            if switch:
                initial = direction*(start@v)
                final = direction*(end@v)
                events.append(dict(run_id=rid,period=period, tick=t, size=size, eligible=row["eligible"],
                    initial=initial, final=final, aligned=initial>0,
                    retained90=final>=.9*initial if initial>0 else np.nan,
                    reduced=final<initial, lost=final<=0 if initial>0 else np.nan))
            pair = None
            if switch and row["eligible"] and period=="early":
                pair = positive_pair(-direction,removed,added,edge,cost)
            for h in (1,3,5):
                if t+h not in tape or age+h>=75:
                    continue
                later, future_cost, _ = tape[t+h]
                if pair is not None:
                    i,j = pair
                    now_net = direction*edge-cost
                    then_net = direction*later-future_cost
                    pairs.append(dict(run_id=rid,tick=t,h=h,old=bot.OPTS[i],new=bot.OPTS[j],
                        old_edge=now_net[i],new_edge=now_net[j],later_edge=then_net[j],
                        still_positive=int(then_net[j]>0), keeps80=int(then_net[j]>=.8*now_net[j])))
                side = np.sign(edge)
                available = abs(edge)>cost
                same = side*later > future_cost
                best = np.argmax(abs(edge)-cost)
                # Can the original opportunity still be entered in the same direction?
                new = np.sign(added)*edge>cost
                retained = np.sign(added)*later>future_cost
                persistence.append(dict(run_id=rid,period=period,h=h, candidates=available.sum(),
                    persistent=(available & same).sum(), top=int(available[best]),
                    top_persists=int(available[best] and same[best]),
                    top_still_best=int(available[best] and same[best] and best==np.argmax(abs(later)-future_cost)),
                    incoming=(abs(added)*new).sum() if switch else 0,
                    incoming_persists=(abs(added)*new*retained).sum() if switch else 0))
    write("pairs",pairs)
    d = pd.DataFrame(events)
    write("rotations", d.groupby(["run_id","period"]).agg(
        switches=("tick","size"), aligned=("aligned","sum"), retained90=("retained90","sum"),
        lost=("lost","sum"), eligible=("eligible","sum")).reset_index())
    m = pd.DataFrame(persistence).groupby(["period","h"]).sum(numeric_only=True)
    for num,den in [("persistent","candidates"),("top_persists","top"),
                    ("top_still_best","top"),("incoming_persists","incoming")]:
        m[num+"_rate"] = m[num]/m[den]
    write("persistence",m.reset_index())


def finance(ids):
    ep = pd.read_csv(EXPORT/"episodes.csv")
    assert len(ep)==len(ids)*len(MODES) and ep.discrepancy.max()<1
    assert not ep.duplicated(["run_id","mode"]).any()
    assert set(ep["mode"])==set(MODES) and set(ep.run_id)==set(ids)
    assert np.isfinite(ep.select_dtypes("number")).all().all()
    # Every strategy has identical observations and holdings until its first intervention.
    first = ep.pivot(index="run_id",columns="mode",values="hold_ticks").apply(
        lambda col: col.fillna("").map(lambda ticks: str(ticks).split(" ")[0]))
    assert first.drop(columns=["baseline","positive_pair"]).nunique(axis=1).eq(1).all()
    rows = []
    for label, subset in [("all",ids),("original",ORIGINAL["validation"]),
                          ("additional",sorted(set(ids)-set(ORIGINAL["validation"])))]:
        frames = {m:ep[ep["mode"]==m].set_index("run_id").loc[subset] for m in MODES}
        ref = frames["baseline"]
        w = weights(len(subset))
        diffs = np.column_stack([frames[m].pnl-ref.pnl for m in MODES])
        lo,hi = simultaneous(diffs,w)
        for i,m in enumerate(MODES):
            d = frames[m]
            rows.append(dict(cohort=label,mode=m,n=len(d),pnl=d.pnl.mean(),affected=(d.held>0).sum(),
                held_ticks=d.held.sum(),cost_change=(d.costs-ref.costs).mean(),
                fines_change=(d.fines-ref.fines).mean(),drawdown_change=(d.drawdown-ref.drawdown).mean(),
                contracts_change=(d.contracts-ref.contracts).mean(),sim_low=lo[i],sim_high=hi[i],
                **paired(diffs[:,i],w)))
    write("policy_comparison",rows)


def chart():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    def table(name):
        return pd.read_csv(EXPORT/f"{name}.csv")

    navy, teal, orange = "#132F47", "#00796F", "#C65027"
    plt.rcParams.update({"font.size":10,"text.color":navy,"axes.labelcolor":navy,
                         "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#D6DFE3"})
    fig, axes = plt.subplots(2,2,figsize=(12,8))
    fig.subplots_adjust(top=.81, bottom=.10, left=.09, right=.96, hspace=.64, wspace=.45)
    fig.text(.045,.933,"Convergence continues, but the best trade changes",weight="bold",size=19)
    fig.text(.045,.885,"OP3     /     84 validation markets     /     Weeks 2–4     /     Early decisions at ticks 4–14 after each announcement")
    a,b,c,d = axes.ravel()
    for ax,title in zip((a,b,c,d),("Average gap closed per three ticks","Chance of further convergence over three ticks",
                                   "How much of the better opportunity remains?","Change in average terminal profit")):
        ax.set_title(title,loc="left",weight="bold",pad=12,fontsize=12)
        ax.set_axisbelow(True)
        ax.grid(axis="y" if ax!=d else "x",color="#E9EFF3")
    s = table("trajectory").query("split == 'validation'")
    a.plot(s.start,s["mean"],"o-",ms=4,color=teal,lw=2)
    a.set(xlabel="Ticks since announcement at start of interval",ylabel="Volatility points",ylim=(-.10,1.75))
    q = table("momentum").query("period == 'early' and separation == 0")
    b.bar(range(4),q.shrinks,color=["#ADC9CC","#75B5B4","#399D99",teal],width=.68)
    for i,y in enumerate(q.shrinks):
        b.text(i,y+.035,f"{y:.1%}",ha="center",weight="bold")
    b.set_xticks(range(4),["Slowest","2","3","Fastest"])
    b.set(ylim=(0,1),xlabel="Speed over the previous three ticks within similar gaps")
    b.yaxis.set_major_formatter(PercentFormatter(1))
    pairs = table("pairs").groupby("h")[["still_positive","keeps80"]].mean()
    c.plot(pairs.index,pairs.still_positive,"o-",color=navy,label="Positive entry edge")
    c.plot(pairs.index,pairs.keeps80,"o-",color=orange,label="At least 80% of initial edge")
    c.set(ylim=(0,1),xticks=[1,3,5],xlabel="Ticks after a switch with two positive edges")
    c.yaxis.set_major_formatter(PercentFormatter(1))
    c.legend(frameon=False,loc="center right")
    p = table("policy_comparison").query("cohort == 'all'").set_index("mode")
    keys = ["leg1","wait1","positive_pair","leg_adaptive","adaptive","wait3","wait5","rolling"]
    p = p.loc[keys]
    for i,row in enumerate(p.itertuples()):
        color = orange if row.Index=="positive_pair" else navy
        d.plot([row.sim_low/1000,row.sim_high/1000],[i,i],lw=2,color=color)
        d.plot(row.gain/1000,i,"o",color=color)
    d.set_yticks(range(8),["One option · 1 tick","All · 1 tick","Positive pair","One · adaptive",
                         "All · adaptive","All · 3 ticks","All · 5 ticks","All · rolling"])
    d.invert_yaxis()
    d.axvline(0,color=teal)
    d.set_xlabel("Thousands of dollars vs Phase 3   /   95% simultaneous intervals")
    fig.savefig(EXPORT.parent/"findings.png",dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true",
                        help="Rebuild portfolio comparisons and the chart from exported tables")
    args = parser.parse_args()
    parts = splits()
    ids = parts["validation"]
    with threadpool_limits(limits=1):
        if not args.report_only:
            train, valid = [pd.read_parquet(LOCAL/f"{s}.parquet") for s in ("train","validation")]
            assert sorted(train.run_id.unique()) == parts["train"]
            assert sorted(valid.run_id.unique()) == ids
            dynamics(train,valid,ids)
            ablation(train,valid,ids)
            option_study(valid,ids)
        finance(ids)
        chart()
