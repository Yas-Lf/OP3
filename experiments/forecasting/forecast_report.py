"""Rebuild Phase 3 tables and charts using only the exported validation files."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT/"results/forecasting"
OUT = REPORT/"diagnostics"
KEY = ["horizon", "model", "window", "alpha"]
EXPERT = (5, "curve", "all", 0.)
PICK = (3, "mlp", "next14", 1.)
DRAWS = 20000


def weights(n):
    # Each bootstrap row gives multiplicities of complete markets in a paired sample.
    return np.random.default_rng(2026).multinomial(n, np.full(n, 1/n), size=DRAWS)/n


def simultaneous(diffs, w):
    """Max standardized centered bootstrap deviations across the fixed comparison menu."""
    mean = diffs.mean(axis=0)
    se = diffs.std(axis=0, ddof=1)/np.sqrt(len(diffs))
    z = (diffs-mean)/np.where(se>0,se,1.)
    critical = np.quantile(np.max(np.abs(np.einsum("bi,ij->bj",w,z)),axis=1), .95)
    return mean-critical*se,mean+critical*se


def paired(diff, w):
    low, high = np.quantile(np.einsum("bi,i->b",w,diff), [.025,.975])
    return dict(gain=np.mean(diff),median_gain=np.median(diff),worst_gain=diff.min(),
                wins=int((diff>.01).sum()),win_pct=100*np.mean(diff>.01),
                ci_low=low,ci_high=high)


def summarize(episodes, oracle, subsets):
    results, comparisons = [], []
    for label, ids in subsets.items():
        groups = {k:g.set_index("run_id").loc[ids] for k,g in episodes.groupby(KEY)}
        assert len(groups)==31 and all(len(g)==len(ids) for g in groups.values())
        w=weights(len(ids))
        ref=groups[EXPERT].pnl
        diffs=np.column_stack([g.pnl-ref for g in groups.values()])
        lo,hi=simultaneous(diffs,w)
        for i,(key,g) in enumerate(groups.items()):
            h,model,window,a=key
            pnl=g.pnl
            base=groups[h,"curve","all",0.].pnl
            result=dict(cohort=label,n=len(ids),**dict(zip(KEY,key)),
                        mean=pnl.mean(),median=pnl.median(),p10=pnl.quantile(.1),worst=pnl.min(),
                        sd=pnl.std(),max_drawdown=g.drawdown.max(),mean_drawdown=g.drawdown.mean(),
                        fines=g.fines.mean(),fees=g.fees.mean(),spread=g.spread.mean(),
                        costs=(g.spread+g.fees).mean(),contracts=g.contracts.mean(),
                        option_orders=g.orders.mean(),rtm_orders=g.rtm_orders.mean(),
                        **paired(diffs[:,i],w),sim_low=lo[i],sim_high=hi[i],
                        gain_vs_same_horizon=(pnl-base).mean())
            if window in ("all","next14"):
                diag=oracle[(oracle.horizon==h)&(oracle.window==window)]
                future=diag.set_index("run_id").loc[ids,"oracle_pnl"]
                opportunity=(future-base).mean()
                result.update(oracle_mean=future.mean(),oracle_gain=opportunity,
                              captured_pct=100*(pnl-base).mean()/opportunity if opportunity>0 else np.nan)
            results.append(result)
            if key!=PICK:
                comparisons.append(dict(cohort=label,**dict(zip(KEY,key)),
                                        **paired((groups[PICK].pnl-pnl).to_numpy(),w)))
    return pd.DataFrame(results),pd.DataFrame(comparisons)


def chart(episodes,summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,
                         "font.size":10,"axes.titleweight":"bold"})
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12,5.5),gridspec_kw={"width_ratios":[1.1,1]})
    fig.subplots_adjust(top=.76,bottom=.22,left=.15,right=.97,wspace=.32)
    fig.text(.035,.91,"Where the volatility correction earned money",fontsize=18,weight="bold")
    fig.text(.035,.845,"84 validation markets   /   Average net P&L change against the original five-tick expert",color="#455468")
    fmt=FuncFormatter(lambda x,_: ("−" if x<0 else "")+f"${abs(x):.0f}k")
    rows=summary[summary.cohort=="expanded84"].set_index(KEY).sort_index()
    order=[(3,"mlp",p,1.) for p in ("next14","all","first15","regular","announcement")]
    order.append((3,"curve","all",0.))
    names=["Following 14 ticks","All eligible ticks","First 15 incl. news","Regular only","Announcement only","Curve only"]
    ax.axvline(0,color="#8895a6",lw=1)
    for i,k in enumerate(order):
        row=rows.loc[k]
        color="#007869" if i==0 else "#385571"
        ax.hlines(i,row.ci_low/1000,row.ci_high/1000,color=color,lw=2.5)
        ax.scatter(row.gain/1000,i,color=color,s=45)
    ax.set_yticks(range(len(names)),names)
    ax.set_ylim(len(names)-.5,-.5)
    ax.xaxis.set_major_formatter(fmt)
    ax.set_title("Three-tick horizon by intervention",loc="left",pad=14)
    ax.set_xlabel("Mean gain and paired 95% interval")
    g=episodes.groupby(KEY)
    diff=(g.get_group(PICK).set_index("run_id").pnl-g.get_group(EXPERT).set_index("run_id").pnl).sort_values()/1000
    bx.bar(np.arange(len(diff)),diff,width=.9,color=np.where(diff>0,"#007869","#c76632"))
    bx.axhline(0,lw=.8,color="#455468")
    bx.yaxis.set_major_formatter(fmt)
    bx.set_title(f"Following 14 ticks won on {(diff>0).sum()} of {len(diff)} markets",loc="left",pad=14)
    bx.set_xlabel("Individual markets sorted by gain")
    bx.set_xticks([])
    for a in (ax,bx):
        a.set_axisbelow(True)
        a.grid(axis="x" if a==ax else "y",color="#e4e8ed")
    fig.text(.035,.055,"Positive values favor the candidate. Intervals resample whole markets and are pointwise. See the report for simultaneous intervals.",fontsize=9)
    fig.savefig(REPORT/"paired_gains.png",dpi=160)
    plt.close(fig)

    errors=pd.read_csv(OUT/"forecast_errors.csv")
    data=errors[(errors.cohort=="expanded84")&(errors.horizon==3)].pivot(index="period",columns="model",values="mae")
    fig,axes=plt.subplots(1,2,figsize=(11,4.8),gridspec_kw={"width_ratios":[1,2.8]})
    fig.subplots_adjust(top=.74,bottom=.24,left=.09,right=.98,wspace=.23)
    fig.text(.045,.90,"The forecast improves after the first market reaction",fontsize=17,weight="bold")
    fig.text(.045,.82,"Three-tick mean absolute error in volatility percentage points   /   Lower is better",color="#455468")
    for a,keys,labels in [(axes[0],["announcement"],["Announcement"]),
                          (axes[1],["reaction","secondary","regular","week1"],["Ticks +1 to +5","Ticks +6 to +14","Regular","Week 1"])]:
        x=np.arange(len(keys))
        for offset,key,c,name in [(-.18,"curve","#385571","Expert curve"),(.18,"mlp","#007869","Neural correction")]:
            bars=a.bar(x+offset,data.loc[keys,key],width=.36,color=c,label=name)
            a.bar_label(bars,fmt="%.2f",padding=3)
        a.set_xticks(x,labels)
        a.set_ylim(0,8.5 if len(keys)==1 else 1.65)
        a.set_axisbelow(True)
        a.grid(axis="y",color="#e4e8ed")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower left",bbox_to_anchor=(.035,.025),ncol=2,frameon=False)
    fig.text(.58,.066,"Panels use different vertical scales.",fontsize=9)
    fig.savefig(REPORT/"forecast_accuracy.png",dpi=160)
    plt.close(fig)


def main():
    episodes=pd.read_csv(OUT/"episodes.csv")
    oracle=pd.read_csv(OUT/"oracle_diagnostics.csv")
    original=sorted(json.loads((ROOT/"results/phase_1/manifest.json").read_text())["splits"]["validation"])
    ids=sorted(episodes.run_id.unique())
    assert len(ids)==84 and len(original)==53 and set(original)<=set(ids)
    assert len(episodes)==31*84 and len(oracle)==6*84
    assert not episodes.duplicated(KEY+["run_id"]).any()
    assert not oracle.duplicated(["horizon","window","run_id"]).any()
    summary,comparisons=summarize(episodes,oracle,dict(expanded84=ids,original53=original,
                                                      additional31=sorted(set(ids)-set(original))))
    summary.to_csv(OUT/"profitability.csv",index=False,float_format="%.5f")
    comparisons.to_csv(OUT/"leader_pairs.csv",index=False,float_format="%.5f")
    chart(episodes,summary)


if __name__=="__main__":
    main()
