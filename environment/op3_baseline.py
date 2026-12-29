"""Rule-based baseline for the OP3 v1 environment.

    python op3_baseline.py                 # every usable run
    python op3_baseline.py --split test    # one group only
    python op3_baseline.py --run RUN_ID    # one run

Writes to results/baseline_v1/ (change with --out):
    runs.csv        one row per run: final P&L and checks
    ticks.parquet   one row per run and tick: action, fills, costs, the four reward parts, account
    evaluation.parquet   P&L over the next 3, 15 and 30 ticks and to settlement. Looks ahead: never give it to a policy
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from op3_env import OPTIONS, OP3Env, Trade, split_of

SIZE = 10


def baseline(state):
    """Trade the option with the largest abs(announced_vol - implied_vol) * vega, 10 contracts."""
    best, best_score = None, 0.0
    for name, o in state["options"].items():
        if not o["implied_vol_reliable"]:
            continue
        gap = state["announced_vol"] - o["implied_vol"]
        if abs(gap) * o["vega"] > best_score:
            best, best_score = Trade(name, "buy" if gap > 0 else "sell", SIZE), abs(gap) * o["vega"]
    return best


def play(env, run_id, policy=baseline):
    """Run one episode. Return its summary and its per-tick log."""
    state, done, rows = env.reset(run_id), False, []
    while not done:
        state, reward, done, info = env.step(policy(state))
        rows.append(log_row(run_id, reward, info))
    fills = [r for r in rows if r["fill_size"]]
    summary = {
        "run_id": run_id,
        "split": split_of(run_id, env.settings),
        "final_pnl": info["settlement"]["nlv"],
        "reward_sum": sum(r["reward"] for r in rows),
        "costs": sum(r["costs"] for r in rows),
        "delta_fines": sum(r["delta_fine"] for r in rows),
        "ticks": len(rows),
        "option_trades": len(fills),
        "last_option_trade_tick": max((r["tick"] for r in fills), default=None),
        "rejected": sum(r["status"] == "rejected" for r in rows),
        "skipped_unusable": sum(r["status"] == "skipped_unusable" for r in rows),
        "max_rtm": max(abs(r["rtm_position"]) for r in rows),
        "max_option_gross": max(sum(abs(r[o]) for o in OPTIONS) for r in rows),
        "max_option_net": max(abs(sum(r[o] for o in OPTIONS)) for r in rows),
        "max_limit_usage": max(r["limit_usage"] for r in rows),
        "ticks_outside_band": sum(r["outside_delta_band"] for r in rows),
        "accepted_trades_outside_band": sum(r["outside_delta_band"] for r in fills),
    }
    return summary, rows


def log_row(run_id, reward, info):
    fill, action = info["option_fill"] or {}, info["action"]
    return {
        "run_id": run_id, "tick": info["tick"], "usable": info["usable"], "status": info["status"],
        "reject_reasons": ",".join(info["reject_reasons"]),
        "action": f"{action.side} {action.size} {action.option}" if action else "",
        "fill_option": fill.get("option"), "fill_side": fill.get("side"),
        "fill_size": fill.get("size", 0), "fill_price": fill.get("price"),
        "hedge_orders": json.dumps([[x["size"] if x["side"] == "buy" else -x["size"], x["price"]]
                                    for x in info["hedge_orders"]]),
        "fees": info["fees"], "spread_costs": info["spread_costs"],
        "reward": reward, **info["reward_parts"], "limit_usage": info["limit_usage"],
        "rtm_position": info["rtm_position"], **info["option_positions"],
        "cash": info["cash"], "nlv": info["nlv"],
        "portfolio_delta": info["portfolio_delta"], "portfolio_vega": info["portfolio_vega"],
        "delta_fine": info["delta_fine"],
        "outside_delta_band": info["outside_delta_band"],
    }


_env = None


def _play_many(run_ids):
    global _env
    _env = _env or OP3Env()
    return [(*play(_env, r), _env.evaluation_log()) for r in run_ids]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--split", choices=["train", "validation", "test"])
    a.add_argument("--run")
    a.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results" / "baseline_v1"))
    a = a.parse_args()

    global _env
    _env = OP3Env()
    ids = [a.run] if a.run else [r for r in _env.run_ids if a.split in (None, split_of(r))]
    workers = min(os.cpu_count() or 1, 4, len(ids))
    with ProcessPoolExecutor(workers) as pool:
        played = [x for part in pool.map(_play_many, [ids[i::workers] for i in range(workers)]) for x in part]
    runs = pd.DataFrame([s for s, _, _ in played]).sort_values("run_id", ignore_index=True)
    ticks = pd.DataFrame([r for _, rows, _ in played for r in rows]).sort_values(["run_id", "tick"])
    evaluation = pd.concat([e for _, _, e in played]).sort_values(["run_id", "tick"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / "runs.csv", index=False)
    ticks.to_parquet(out / "ticks.parquet", index=False)
    evaluation.to_parquet(out / "evaluation.parquet", index=False)

    print(f"Runs: {len(runs)}")
    print(f"Average final P&L: ${runs.final_pnl.mean():,.2f}")
    print(runs.groupby("split").final_pnl.agg(["count", "mean", "median", "std", "min", "max"]).round(2).to_string())
    print(f"Largest gap between reward sum and final P&L: ${(runs.reward_sum - runs.final_pnl).abs().max():.2e}")
    print(f"Last tick with an option trade: {runs.last_option_trade_tick.max()}")
    print(f"Largest positions: RTM {runs.max_rtm.max():,}, option gross {runs.max_option_gross.max():,}, "
          f"option net {runs.max_option_net.max():,}")
    print(f"Accepted trades that end outside the delta band: {runs.accepted_trades_outside_band.sum()}")
    print(f"Ticks outside the delta band: {runs.ticks_outside_band.sum()}")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
