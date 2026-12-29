"""Reproduce the V1 behavioral case study from local Phase 1 snapshots."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sb3_contrib import MaskablePPO

from op3_gym import TradingEnv

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/phase_2"
POLICIES = [("0.93", 43), ("0.90", 42), ("0.99", 42)]


def replay(lam, seed, ids):
    label = f"{lam}-{seed}"
    folder = ROOT / f"models/phase_1/lambda-{lam}/seed-{seed}/999424"
    model = MaskablePPO.load(folder/"policy.zip", device="cpu")
    active, rows = [], []
    for run in ids:
        env = TradingEnv("validation")
        obs, _ = env.reset(options={"run_id":run})
        active.append((env, obs))
    while active:
        actions, _ = model.predict(np.stack([o for _, o in active]), deterministic=True,
                                   action_masks=np.stack([e.action_masks() for e, _ in active]))
        remaining = []
        for (env, _), action in zip(active, actions):
            sim = env.sim
            s = sim._state()
            obs, _, done, _, info = env.step(action)
            assert info["status"] != "rejected"
            fill = info["option_fill"]
            name = fill["option"] if fill else ""
            q = (fill["size"] if fill["side"] == "buy" else -fill["size"]) if fill else 0
            before = s["account"]["option_positions"].get(name, 0)
            closed = min(abs(q), abs(before)) if q*before < 0 else 0
            option = s["options"].get(name, {})
            gap = option["implied_minus_announced"] if option.get("implied_vol_reliable") else np.nan
            pos = list(info["option_positions"].values())
            rows.append(dict(policy=label, run_id=sim.run_id, tick=s["tick"], option=name,
                signed_contracts=q, closed=closed, iv_gap=gap, announced=s["announced_vol"],
                forecast_low=s["next_week_vol_low"], forecast_high=s["next_week_vol_high"],
                gross=sum(map(abs,pos)), net=sum(pos), rtm=info["rtm_position"],
                delta=info["portfolio_delta"], fine=info["delta_fine"], costs=info["reward_parts"]["costs"],
                nlv_start=s["account"]["nlv"], pnl=info["reward_parts"]["hedged_pnl"]))
            if not done:
                remaining.append((env, obs))
        active = remaining
    df = pd.DataFrame(rows)
    ref = pd.read_csv(folder/"scores.csv").query("split=='validation'").set_index("run_id")
    got = df.groupby("run_id").agg(final_pnl=("pnl","sum"), fines=("fine","sum"),
        costs=("costs","sum"), trades=("signed_contracts",lambda x: x.ne(0).sum()))
    assert set(got.index) == set(ref.index)
    np.testing.assert_allclose(got, ref.loc[got.index,got.columns], rtol=0, atol=1e-6)
    return df


def summarize(data):
    rows = []
    for (policy, run), x in data.groupby(["policy", "run_id"]):
        q = x.signed_contracts
        gap = q*x.iv_gap
        rows.append(dict(policy=policy, run_id=run, pnl=x.pnl.sum(), costs=x.costs.sum(),
            fines=x.fine.sum(), trades=q.ne(0).sum(), ticks=len(x), volume=q.abs().sum(),
            closed=x.closed.sum(), buys=q.clip(lower=0).sum(),
            calls=q[x.option.str.endswith("C", na=False)].abs().sum(),
            one_lots=q.abs().eq(1).sum(), hundred_lots=q.abs().eq(100).sum(),
            net_at_10=x.loc[x.tick.eq(10), "net"].item(),
            high_gross=x.gross.ge(2250).sum(), hedge_cap=x.rtm.abs().eq(50000).sum(),
            fined_ticks=x.fine.gt(0).sum(), final_week_fines=x.loc[x.tick.ge(225),"fine"].sum(),
            reliable=gap.count(), aligned=gap.lt(0).sum()))
    episodes = pd.DataFrame(rows)
    episodes.to_csv(OUT/"episodes.csv", index=False, float_format="%.8f")
    ref = episodes[episodes.policy.eq("0.93-43")]
    sample = ref.loc[ref.fines.idxmax(),"run_id"]
    data[data.run_id.eq(sample)].sort_values(["tick","policy"]).to_csv(
        OUT/"example.csv", index=False, float_format="%.8f")
    trades = data[data.signed_contracts.ne(0)]
    trades.groupby(["policy","option"]).signed_contracts.agg(
        fills="size", volume=lambda q:q.abs().sum(), signed_net="sum").to_csv(OUT/"options.csv")


def main():
    torch.set_num_threads(1)
    m = json.loads((ROOT/"results/phase_1/manifest.json").read_text())
    ids = m["splits"]["validation"]
    data = pd.concat([replay(l,s,ids) for l,s in POLICIES],ignore_index=True)
    OUT.mkdir(exist_ok=True)
    summarize(data)


if __name__ == "__main__":
    main()
