"""Build Phase 4D–G comparisons from committed whole-market results without fitted weights."""
import numpy as np
import pandas as pd

from control_study import DEST, FIXED, ADAPT, MENU, check, cohorts
from execution_stress import SEEDS, SCENARIOS, selected
from forecast_report import paired, simultaneous, weights
from profit_periods import ORIGINAL
from switch_replay import EXPORT


def export(name,rows):
    pd.DataFrame(rows).to_csv(DEST/f"{name}.csv",index=False,float_format="%.6f")


def completeness(d,ids,menu):
    assert sorted(d.run_id.unique())==ids and set(d.policy)==set(menu)
    assert not d.duplicated(["run_id","policy"]).any()
    assert len(d)==len(ids)*len(menu)
    assert np.isfinite(d.select_dtypes("number").to_numpy()).all()
    np.testing.assert_allclose(d.week1+d.news+d.regular,d.pnl,atol=1e-5,rtol=0)


def paired_menu(diffs):
    w = weights(len(diffs))
    lo,hi = simultaneous(diffs.to_numpy(),w)
    return {key:dict(**paired(diffs[key].to_numpy(),w),sim_low=lo[j],sim_high=hi[j])
            for j,key in enumerate(diffs)}


def optimizer(screen,valid):
    ids = cohorts()
    for name,d in [("screen",screen),("validation",valid)]:
        completeness(d,ids[name],MENU)
    check(valid)
    fixed,adaptive = selected(screen)
    scores = screen.groupby("policy").pnl.mean()
    paths = valid.pivot(index="run_id",columns="policy",values="pnl")
    diffs = paths.sub(paths.base,axis=0)
    comparisons = paired_menu(diffs)
    old = paths.index.isin(ORIGINAL["validation"])
    assert sum(old)==53
    rows = []
    for name,g in valid.groupby("policy"):
        n = g.decisions.sum()
        rows.append(dict(policy=name,kind="fixed" if name in FIXED else "adaptive",
            selected=name in (fixed,adaptive),screen_gain=scores[name]-scores.base,
            mean=g.pnl.mean(),p10=g.pnl.quantile(.1),drawdown=g.drawdown.mean(),
            original=diffs.loc[old,name].mean(),additional=diffs.loc[~old,name].mean(),
            costs=(g.option_cost+g.hedge_cost).mean(),hedge_cost=g.hedge_cost.mean(),
            stock_move=g.stock_move.mean(),fines=g.fines.mean(),contracts=g.contracts.mean(),
            breaches=g.breaches.mean(),gross=g.gross.sum()/n,vega=g.abs_vega.sum()/n,
            full_gross=g.gross_full.sum()/n,full_net=g.net_full.sum()/n,
            valuable_gross=g.gross_value.sum()/n,valuable_net=g.net_value.sum()/n,
            different_ticks=g.different_ticks.mean(),week1=g.week1.mean(),news=g.news.mean(),
            regular=g.regular.mean(),**comparisons[name]))
    export("optimizer",rows)
    # Each hindsight choice follows one intact trajectory from tick zero through settlement.
    w = weights(len(paths))
    choices = {"fixed":paths[fixed],"adaptive":paths[adaptive],
               "hindsight_fixed":paths[list(FIXED)].max(axis=1),
               "hindsight_all":paths.max(axis=1)}
    export("selection",[dict(choice=key,mean=col.mean(),**paired((col-paths[fixed]).values,w))
                        for key,col in choices.items()])
    return fixed,adaptive


def stress(frame,leaders):
    ids = cohorts()["validation"]
    ref = pd.read_csv(EXPORT/"episodes.csv")
    assert set(frame.scenario)==set(SCENARIOS)
    assert not frame.duplicated(["scenario","policy","seed","run_id"]).any()
    for name,g in frame.groupby("scenario"):
        paired_stress = name in ("combined","repair")
        seeds = SEEDS if paired_stress or name in ("partial","late","miss") else SEEDS[:1]
        menu = {"base"}
        if paired_stress or name=="clean":
            menu.update(["positive_pair","wait1"])
        if paired_stress:
            menu.update(leaders)
        assert set(g.seed)==set(seeds)
        for _,run in g.groupby("seed"):
            completeness(run,ids,menu)
        np.testing.assert_allclose(g.slippage, g.contracts*SCENARIOS[name].slippage,atol=.01)
        if name=="clean":
            for policy,d in g.groupby("policy"):
                m = "baseline" if policy=="base" else policy
                original = ref[ref["mode"]==m].set_index("run_id").loc[ids]
                x = d.set_index("run_id").loc[ids]
                np.testing.assert_allclose(x.pnl,original.pnl,rtol=0,atol=1)
                assert (x.contracts==original.contracts).all() and (x.held==original.held).all()
    # A random execution seed is a repeat, not another independent market.
    avg = frame.groupby(["scenario","policy","run_id"]).mean(numeric_only=True)
    pnl = avg.pnl.unstack([0,1])
    clean = pnl["clean","base"]
    contrasts = {}
    for scenario,policy in pnl:
        ref = pnl[scenario,"base"] if policy!="base" else clean
        contrasts[scenario,policy] = pnl[scenario,policy]-ref
    for name in sorted(pnl["repair"].columns):
        contrasts["repair_effect",name] = pnl["repair",name]-pnl["combined",name]
    stats = paired_menu(pd.DataFrame(contrasts))
    rows = []
    for (scenario,name),summary in stats.items():
        source = "repair" if scenario=="repair_effect" else scenario
        g = avg.loc[source,name]
        if scenario=="repair_effect":
            reference = "combined/"+name
        else:
            reference = "clean/base" if name=="base" else scenario+"/base"
        rows.append(dict(scenario=scenario,policy=name,reference=reference,mean=g.pnl.mean(),
                         fines=g.fines.mean(),drawdown=g.drawdown.mean(),p10=g.pnl.quantile(.1),
                         costs=(g.hedge_cost+g.option_cost).mean(),contracts=g.contracts.mean(),
                         expired=g.expired.mean(),rejected=g.rejected.mean(),**summary))
    export("execution_summary",rows)
    # With quotes, decisions and fill counts fixed, a per-contract surcharge is exactly linear.
    slip = []
    for name,g in avg.loc["clean"].groupby(level="policy"):
        for dollars in (0,.25,.5,1,2):
            p = g.pnl-dollars*g.contracts
            slip.append(dict(policy=name,dollars=dollars,pnl=p.mean(),profitable=(p>0).sum()))
    export("slippage",slip)


def chart():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    controls = pd.read_csv(DEST/"optimizer.csv").set_index("policy")
    execution = pd.read_csv(DEST/"execution_summary.csv")
    base = execution[execution.policy=="base"].set_index("scenario")
    navy,teal,orange = "#15324b","#00796f","#bd4a27"
    plt.rcParams.update({"font.size":10,"text.color":navy,"axes.labelcolor":navy,
                         "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#d6dfe3"})
    fig,(a,b) = plt.subplots(1,2,figsize=(13,6.7))
    fig.subplots_adjust(left=.16,right=.96,bottom=.16,top=.76,wspace=.65)
    fig.text(.035,.916,"What changes the expert’s profit?",weight="bold",size=19)
    fig.text(.035,.855,"84 validation markets    /    Mean terminal profit after spreads, fees and delta fines    /    Dollar amounts in thousands")
    for ax in (a,b):
        ax.grid(axis="x",color="#e8eef1")
        ax.set_axisbelow(True)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v:,.0f}"))
    a.set_title("Optimizer changes under immediate fills",weight="bold",loc="left",pad=12)
    labels = {"confidence":"Forecast error cap","risk":"Vega cap","opportunity":"Weak edge cap",
              "reserve":"Reserve capacity","reserve_force":"Force reduction","band0":"Zero hedge band",
              "band4000":"4,000 band","band7000":"7,000 band","exit0":"Ignore exit costs",
              "exit50":"50% exit costs","exit100":"Full exit costs","edge75":"Scale edge ×0.75",
              "edge125":"Scale edge ×1.25","h1":"1 tick","h5":"5 ticks"}
    rows = controls.loc[list(labels)].sort_values("gain",ascending=False)
    for i,r in enumerate(rows.itertuples()):
        color = orange if r.sim_high<0 else (teal if r.sim_low>0 else navy)
        a.plot([r.sim_low/1000,r.sim_high/1000],[i,i],color=color,lw=2)
        a.plot(r.gain/1000,i,"o",color=color,ms=5)
    a.axvline(0,color=teal,alpha=.75)
    a.set_yticks(range(len(rows)),[labels[k] for k in rows.index])
    a.invert_yaxis()
    a.set_xlabel("Change vs Phase 3   /   simultaneous 95% intervals",labelpad=10)
    b.set_title("Execution shocks with Phase 3 settings",weight="bold",loc="left",pad=12)
    labels = {"clean":"Full fills","partial":"Partial fills","miss":"Missed orders","late":"Delayed orders",
              "batch3":"Three batches","batch1":"One batch","combined":"Combined","repair":"With hedge repair"}
    for i,r in enumerate(base.loc[list(labels)].itertuples()):
        color = teal if r.Index in ("clean","repair") else navy
        b.barh(i,r.mean/1000,color=color,height=.56)
        b.text(r.mean/1000+15,i,f"{r.mean/1000:,.0f}",va="center",weight="bold")
    b.set_yticks(range(len(labels)),list(labels.values()))
    b.set_xlim(0,base["mean"].max()/1000*1.14)
    b.invert_yaxis()
    b.set_xlabel("Average P&L   /   synthetic execution conditions",labelpad=10)
    fig.text(.035,.032,"Left panel shows selected comparisons. Full tables include the large fixed capacity reductions. Combined shocks use three execution seeds per market.",size=9)
    fig.savefig(DEST.parent/"comparisons.png",dpi=160)
    plt.close(fig)


def main():
    read = lambda name: pd.read_csv(DEST/f"{name}.csv")
    leaders = optimizer(read("screen"),read("validation"))
    print("Screen winners",leaders)
    stress(pd.concat([read("execution"),read("challengers")],ignore_index=True),leaders)
    chart()


if __name__=="__main__":
    main()
