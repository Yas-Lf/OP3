"""Paired hedge replay on frozen OP3 validation paths. No learning."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import MethodType

import numpy as np
import pandas as pd
import torch
from sb3_contrib import MaskablePPO

from op3_env import RTM_FEE
from op3_v2 import band_order, hedge_orders
from op3_gym import DOLLARS
from op3_v2_gym import ExperimentEnv
from phase1 import manifest
POLICIES = [(lam, seed) for lam in ("0.90", "0.93") for seed in range(42,47)] + [("0.99",42)]

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/hedging"
CACHE = ROOT / "models/hedge_replay"
TARGETS = {"H1": 7000, "H2": 5000}


class Stats:
    def __init__(self):
        self.peak = self.drawdown = self.shares = self.fines = 0.
        self.rtm_cost = self.option_cost = self.abs_delta = self.ticks = self.breaches = 0
        self.pnl = 0.

    def mark(self, delta, fine, shares, cost, option_cost, pnl):
        self.ticks += 1
        self.breaches += int(abs(delta)>7000)
        self.abs_delta += abs(delta)
        self.shares += shares
        self.fines += fine
        self.rtm_cost += cost
        self.option_cost += option_cost
        self.pnl = pnl
        self.peak = max(pnl, self.peak)
        self.drawdown = max(self.drawdown, self.peak-pnl)

    def row(self, label, run, mode, rule):
        return dict(policy=label, run_id=run, mode=mode, hedge=rule, pnl=self.pnl,
                    rtm_cost=self.rtm_cost, option_cost=self.option_cost, fines=self.fines,
                    shares=self.shares, mean_abs_delta=self.abs_delta/self.ticks,
                    breach_ticks=self.breaches, drawdown=self.drawdown)


class Shadow(Stats):
    """Keep H0 option fills. Track only the difference in RTM cash, fines and inventory."""
    def __init__(self, target):
        super().__init__()
        self.target = target
        self.position = 0
        self.cash_diff = 0.

    def update(self, info, quote, end_price, option_delta, pnl, option_cost):
        q = band_order(option_delta+self.position, self.position, self.target) if info["usable"] else 0
        self.position += q
        delta = option_delta+self.position
        fine = max(abs(delta)-7000, 0)*.10
        price = quote["ask" if q>0 else "bid"]
        cost = abs(q)*(RTM_FEE+abs(price-quote["mid"]))
        reference_spend = sum((1 if x["side"]=="buy" else -1)*x["size"]*x["price"]+x["fee"]
                              for x in info["hedge_orders"])
        self.cash_diff += reference_spend-q*price-abs(q)*RTM_FEE+info["delta_fine"]-fine
        wealth = pnl+self.cash_diff+(self.position-info["rtm_position"])*end_price
        self.mark(delta, fine, abs(q), cost, option_cost, wealth)


def replay(model, settings, ids, label, rule):
    active, rows = [], []
    for run in ids:
        env = ExperimentEnv("validation", **settings)
        if rule in TARGETS:
            env.sim.band_target = TARGETS[rule]
            env.sim._hedge_orders = MethodType(hedge_orders, env.sim)
        obs, _ = env.reset(options={"run_id":run})
        shadows = {k: Shadow(v) for k,v in TARGETS.items()} if rule=="H0" else {}
        active.append((env,obs,Stats(),shadows,0.,0.))
    while active:
        mask = np.stack([e.action_masks() for e,*_ in active])
        actions, _ = model.predict(np.stack([a[1] for a in active]), deterministic=True, action_masks=mask)
        remaining = []
        for (env,_,stats,shadows,pnl,costs), action in zip(active,actions):
            sim = env.sim
            market = sim._market
            obs, reward, done, _, info = env.step(int(action))
            assert info["status"] != "rejected"
            pnl += reward*DOLLARS
            costs += info["reward_parts"]["costs"]
            if info["advanced"]:
                orders = info["hedge_orders"]
                shares = sum(x["size"] for x in orders)
                rtm_cost = sum(x["fee"]+x["spread_cost"] for x in orders)
                stats.mark(info["portfolio_delta"],info["delta_fine"],shares,rtm_cost,costs-rtm_cost,pnl)
                if shadows:
                    ticks = sim._run.ticks
                    quote = {k:ticks[f][market] for k,f in
                             (("mid","rtm_price"),("bid","rtm_bid"),("ask","rtm_ask"))}
                    end = info["settlement"]["price"] if done else ticks["rtm_price"][sim._market]
                    exposure = info["portfolio_delta"]-info["rtm_position"]
                    for shadow in shadows.values():
                        shadow.update(info,quote,end,exposure,pnl,costs-rtm_cost)
                costs = 0.
            if done:
                np.testing.assert_allclose(pnl,info["settlement"]["nlv"],atol=1e-6,rtol=0)
                rows.append(stats.row(label,sim.run_id,"responsive",rule))
                for k,shadow in shadows.items():
                    rows.append(shadow.row(label,sim.run_id,"fixed",k))
            else:
                remaining.append((env,obs,stats,shadows,pnl,costs))
        active = remaining
    return pd.DataFrame(rows)


def run(job):
    torch.set_num_threads(1)
    label, folder, ids = job
    pilot = label.startswith("prelim")
    settings = json.loads((folder/"config.json").read_text())["settings"] if pilot else dict(execution=False)
    if settings["execution"]:
        settings["direction_lock"] = False  # Historical pilot rules
    ref = pd.read_csv(folder/("validation.csv" if pilot else "scores.csv")).set_index("run_id").loc[ids]
    model = MaskablePPO.load(folder/"policy.zip",device="cpu")
    parts = []
    for rule in ("H0","H1","H2"):
        frame = replay(model,settings,ids,label,rule)
        if rule=="H0":
            base = frame[frame.hedge=="H0"].set_index("run_id").loc[ids]
            np.testing.assert_allclose(base.pnl,ref.final_pnl,atol=1e-5,rtol=0,err_msg=label)
            np.testing.assert_allclose(base.rtm_cost+base.option_cost,ref.costs,atol=1e-5,rtol=0)
            np.testing.assert_allclose(base.fines,ref.fines,atol=1e-5,rtol=0)
        parts.append(frame)
        print(label,rule,round(frame[frame.hedge==rule].pnl.mean()),flush=True)
    pd.concat(parts).to_csv(CACHE/f"{label}.csv",index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=4)
    args = parser.parse_args()
    frozen = json.loads((ROOT/"results/phase_1/manifest.json").read_text())
    current = manifest()
    assert all(current[k]==frozen[k] for k in ("dataset","splits"))
    ids = frozen["splits"]["validation"]
    jobs = [(f"V1-{l}-{s}",ROOT/f"models/phase_1/lambda-{l}/seed-{s}/999424",ids) for l,s in POLICIES]
    jobs += [(f"prelim-{a}-{s}",ROOT/f"models/v2/prelim-{a}-{s}",ids)
             for a in ("D2","B2","D1","B1","C","A") for s in (42,43)]
    CACHE.mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run,j) for j in jobs]
        for f in futures:
            f.result()
    summarize([j[0] for j in jobs], ids)


def summarize(labels, ids):
    OUT.mkdir(exist_ok=True)
    data = pd.concat([pd.read_csv(CACHE/f"{label}.csv") for label in labels],ignore_index=True)
    assert set(data.policy) == set(labels)
    assert len(data) == len(labels)*len(ids)*5
    assert np.isfinite(data.select_dtypes(include="number")).all().all()
    by_policy = data.groupby(["policy","mode","hedge"])
    for _, group in by_policy:
        assert sorted(group.run_id) == sorted(ids)
    baseline = data[data.hedge=="H0"].set_index(["policy","run_id"])
    for metric in ["pnl","rtm_cost","option_cost","fines","drawdown"]:
        data["change_"+metric] = data[metric]-data.join(
            baseline[metric].rename("base"), on=["policy","run_id"]).base
    data["beats_zero"] = data.change_pnl > 0.00001
    data.to_csv(OUT/"episodes.csv",float_format="%.6f",index=False)
    summary = data.groupby(["policy","mode","hedge"]).mean(numeric_only=True)
    summary["worst"] = by_policy.pnl.min()
    summary["p10"] = by_policy.pnl.quantile(.1)
    summary.round(2).to_csv(OUT/"summary.csv")
    leading = data[data.policy.str.startswith(("V1-0.90","V1-0.93"))]
    means = leading.groupby(["mode","hedge"]).mean(numeric_only=True)
    matched = leading.groupby(["mode","hedge","run_id"]).change_pnl.mean()
    means["market_wins"] = (matched > 0).groupby(level=[0,1]).sum()
    means["worst"] = leading.groupby(["mode","hedge"]).pnl.min()
    means["p10"] = leading.groupby(["mode","hedge"]).pnl.quantile(.1)
    means["losses"] = leading.pnl.lt(0).groupby([leading["mode"],leading["hedge"]]).sum()
    means.round(2).to_csv(OUT/"leading_v1.csv")
    responsive = leading[leading["mode"]=="responsive"]
    paired = responsive.pivot_table(index="run_id",columns="hedge",values="pnl")
    paired["H1_gain"] = paired.H1-paired.H0
    paired["H2_gain"] = paired.H2-paired.H0
    paired.round(2).to_csv(OUT/"paired_markets.csv")
    print(means.round(1).to_string())


if __name__=="__main__":
    main()
