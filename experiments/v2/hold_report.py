"""Validate matched E1–E7 outcomes and generate the hold experiment tables."""
import argparse
import json

import numpy as np
import pandas as pd

import torch
from sb3_contrib import MaskablePPO

from hold_experiment import study, INITIAL, ROOT, TARGETS, settings
from op3_v2_gym import ExperimentEnv


def rates(c):
    """Return ratios of totals, with undefined sizes left blank for inactive runs."""
    def ratio(x,y):
        return c[x]/c[y] if c[y] else np.nan
    return dict(hold_pct=100*ratio("holds","ticks"),full_pct=100*ratio("full","ticks"),
                full_active_pct=100*ratio("full","active"),
                voluntary_active_pct=100*ratio("voluntary","active"),
                forced_active_pct=100*ratio("forced","active"),
                orders_per_tick=ratio("orders","ticks"),requests_per_tick=ratio("requests","ticks"),
                contracts_per_request=ratio("contracts","requests"),
                contracts_per_order=ratio("contracts","orders"))


def check_counts(frame):
    assert (frame.ticks == frame.active+frame.holds).all()
    assert (frame.active == frame.full+frame.voluntary+frame.forced).all()
    assert (frame.orders <= 10*frame.active).all()
    assert (frame.requests <= frame.orders).all()
    assert (frame.contracts <= 100*frame.orders).all()
    assert (frame.orders >= frame.full*10).all()


def opening_states(arm, ids):
    env = ExperimentEnv("validation", **settings(arm))
    obs, masks = [], []
    for run in ids:
        obs.append(env.reset(options={"run_id": run})[0])
        masks.append(env.action_masks())
    return torch.as_tensor(np.stack(obs)), np.stack(masks)


@torch.no_grad()
def opening_stats(path, obs, masks):
    model = MaskablePPO.load(path, device="cpu")
    dist = model.policy.get_distribution(obs, action_masks=masks).distribution
    return dict(open_hold_probability_pct=100*dist.probs[:,0].mean().item(),
                open_hold_markets=int((dist.probs.argmax(1)==0).sum()))


def report(sweep=False):
    LOCAL, OUT, JOBS = study(sweep)
    torch.set_num_threads(1)
    frozen = json.loads((ROOT/"results/phase_1/manifest.json").read_text())
    cohort = json.loads((LOCAL/"cohort.json").read_text())
    assert all(cohort[k]==frozen[k] for k in cohort)
    validation = sorted(frozen["splits"]["validation"])
    rows, episodes = [], []
    for arm,seed in JOBS:
        path = LOCAL/f"{arm}-{seed}"
        config = json.loads((path/"config.json").read_text())
        assert config["settings"] == settings(arm)
        assert config["params"]["seed"] == seed
        init = config["initial"]
        assert init["states"] == 218
        assert abs(init["after"]-(INITIAL[arm] or init["before"]))<1e-5
        openings = opening_states(arm,validation)
        previous = 0
        for target in TARGETS:
            training = json.loads((path/f"{target}.json").read_text())
            assert (path/f"{target}.zip").is_file()
            assert target <= training["market_ticks"] < target+4096
            assert training["total_decisions"]-previous == training["decisions"]
            previous = training["total_decisions"]
            scores = pd.read_csv(path/f"{target}.csv")
            assert sorted(scores.run_id)==validation
            assert (scores.arm==arm).all() and (scores.seed==seed).all() and (scores.target==target).all()
            assert np.isfinite(scores.select_dtypes(include="number")).all().all()
            check_counts(scores)
            episodes.append(scores)
            c = scores.sum(numeric_only=True)
            rows.append(dict(arm=arm,seed=seed,target=target,initial_pct=100*init["after"],
                train_ticks=training["market_ticks"],train_decisions=previous,seconds=training["seconds"],
                train_hold_pct=100*training["holds"]/training["ticks"],
                train_full_pct=100*training["full"]/training["ticks"],
                pnl=scores.pnl.mean(),median=scores.pnl.median(),p10=scores.pnl.quantile(.1),
                profitable=int((scores.pnl>0).sum()),fines=scores.fines.mean(),
                rtm_cost=scores.rtm_cost.mean(),option_cost=scores.option_cost.mean(),**rates(c),
                **opening_stats(path/f"{target}.zip", *openings)))
    if sweep:
        # Include the archived unmasked controls without retraining.
        prior = study(False)[1]
        for name, dest in (("runs",rows),("validation",episodes)):
            frame = pd.read_csv(prior/f"{name}.csv")
            controls = frame[frame.arm.isin(["E3","E4"])]
            assert len(controls)==12*(len(validation) if name=="validation" else 1)
            if name=="runs":
                dest.extend(controls.to_dict("records"))
            else:
                check_counts(controls)
                episodes.append(controls)
    data = pd.concat(episodes,ignore_index=True)
    assert not data.duplicated(["arm","seed","target","run_id"]).any()
    assert data.groupby("run_id").ticks.nunique().eq(1).all()
    runs = pd.DataFrame(rows)
    if sweep:
        keys = ["arm","seed","target"]
        counts = data.groupby(keys)[["orders","active","ticks","contracts"]].sum()
        counts["orders_per_active_tick"] = counts.orders / counts.active.replace(0,np.nan)
        counts["contracts_per_tick"] = counts.contracts / counts.ticks
        runs = runs.join(counts[["orders_per_active_tick","contracts_per_tick"]],on=keys)
    comparison = runs.drop(columns="seed").groupby(["target","arm"]).mean()
    OUT.mkdir(exist_ok=True,parents=True)
    data.to_csv(OUT/"validation.csv",index=False,float_format="%.8f")
    runs.round(4).to_csv(OUT/"runs.csv",index=False)
    comparison.round(4).to_csv(OUT/"comparison.csv")
    print(comparison[["pnl","train_hold_pct","hold_pct","full_pct","orders_per_tick","fines"]].round(2))
    return runs


def plot(runs, sweep=False):
    OUT = study(sweep)[1]
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import FuncFormatter
    fig,axes = plt.subplots(2,2,figsize=(11,7.5))
    fig.subplots_adjust(top=.79,bottom=.12,hspace=.44,wspace=.25)
    fig.suptitle("OP3   /   Hold initialization and delta masking",x=.07,y=.98,ha="left",fontsize=17)
    labels = ["E1  Mask · default","E2  Mask · 30%","E3  Fines only · default","E4  Fines only · 30%"]
    arms = ["E1","E2","E3","E4"]
    if sweep:
        arms = ["E3","E5","E6","E7","E4"]
        labels = ["E3  Default","E5  5%","E6  10%","E7  15%","E4  30%"]
    for ax,(key,title) in zip(axes.flat,[
            ("pnl","Validation P&L per episode"),("orders_per_tick","Option orders per tradable tick"),
            ("train_hold_pct","Training ticks with no order"),("hold_pct","Validation ticks with no order")]):
        for i,arm in enumerate(arms):
            df = runs[runs.arm==arm]
            y = df.groupby("target")[key].mean()
            ax.plot(y.index/1000,y,marker="o" if i%2==0 else "s",ls="--" if i%2 else "-",
                    color=["#254b95","#20867f","#a24126","#c8861d","#734a96"][i],lw=2,label=labels[i])
        ax.set_title(title,loc="left",fontsize=12)
        ax.grid(axis="y",alpha=.25)
        ax.set_xticks([25,50,100],["25k","50k","100k"])
        ax.spines[["right","top"]].set_visible(False)
        if key.endswith("pct"):
            ax.set_ylim(-3,103)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v:.0f}%"))
        if key=="pnl":
            ax.axhline(0,color="#777",lw=.7)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f"${v/1000:,.0f}k"))
        if key=="orders_per_tick":
            ax.set_ylim(-.2,10.2)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,.935),ncol=len(arms),frameon=False)
    fig.text(.06,.035,"Market tick targets · Seeds 42 and 43 averaged · Training uses sampled actions per interval. Validation uses deterministic actions on 53 markets.",fontsize=9)
    fig.savefig(OUT/"curves.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep",action="store_true")
    sweep = parser.parse_args().sweep
    plot(report(sweep),sweep)
