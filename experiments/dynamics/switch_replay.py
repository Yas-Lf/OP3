"""Phase 4 diagnostics only. Compare portfolio rotations under full market replay."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from unittest.mock import patch

import numpy as np
import pandas as pd

from benchmark_v3 import ROOT, bot, replay
from forecast_finance import drawdown
from forecast_replay import signals
from profit_periods import DATA, LOCAL, OUT, hedge_only, ledger, splits

EXPORT = ROOT / "results/dynamics/diagnostics"
MODES = ("baseline", "wait1", "wait3", "wait5", "adaptive", "rolling", "leg1", "leg_adaptive",
         "positive_pair")


def rotation(before, after):
    """Same-side contracts moved across options, excluding pure reversals."""
    retained = np.where(before * after > 0, np.sign(before) *
                        np.minimum(abs(before), abs(after)), 0)
    removed, added = before - retained, after - retained
    size = sum(min(np.maximum(s*removed, 0).sum(), np.maximum(s*added, 0).sum())
               for s in (-1, 1))
    return size, removed, added


def continuing(gaps, t, predicted_gap, removed_vega):
    """Check only information available now, including the current proposed reduction."""
    if t < 75 or t % 75 < 4:
        return False
    now, old = gaps.get(t, np.nan), gaps.get(t-3, np.nan)
    return bool(old*now > 0 and abs(old) > abs(now) > abs(predicted_gap)
                and now*removed_vega < 0)


def positive_pair(gap, removed, added, edge, cost):
    """Largest aligned reduction with a positive entry edge and a better same-side alternative."""
    side = -np.sign(gap)
    net = side*edge-cost
    incoming = np.flatnonzero((side*added >= 100) & (net > 0))
    if not len(incoming):
        return None
    j = incoming[net[incoming].argmax()]
    outgoing = np.flatnonzero((side*removed >= 100) & (net > 0) & (net < net[j]))
    if not len(outgoing):
        return None
    return outgoing[abs(removed[outgoing]).argmax()], j


def protect(i, direction, t, sec, snap, vols):
    """Fix one inventory at its current value across every replan. Worker processes run serially."""
    solve = bot.linprog

    def bounded(c, **kwargs):
        # V3 LP columns start with ten buys and ten sells. All lower bounds are zero.
        assert len(c) == 43 and "bounds" not in kwargs
        bounds = [(0, None)] * len(c)
        bounds[i] = bounds[i+10] = (0, 0)
        return solve(c, bounds=bounds, **kwargs)

    assert snap[5][i] * direction > 0
    with patch.object(bot, "linprog", bounded):
        orders, delta = bot.plan(t, sec, snap, vols)
    assert all(name != bot.OPTS[i] for batch in orders for name, _, _ in batch)
    return orders, delta


class Delay:
    """At most one intervention window per announcement except in the rolling check."""
    def __init__(self, mode):
        self.mode = mode
        self.starts = {}
        self.released = set()

    def hold(self, t, qualifies):
        week, age = divmod(t, 75)
        if self.mode == "baseline" or not week or week in self.released:
            return False
        if self.mode == "rolling":
            return 4 <= age <= 14 and qualifies
        if week not in self.starts:
            if not (4 <= age <= 14 and qualifies):
                return False
            self.starts[week] = t
        elapsed = t - self.starts[week]
        if self.mode == "adaptive":
            wait = elapsed < 5 and qualifies
        else:
            wait = elapsed < int(self.mode[-1])
        if not wait:
            self.released.add(week)
        return wait


@lru_cache(None)
def observations():
    frame = pd.read_parquet(LOCAL/"validation.parquet", columns=["run_id", "tick", "gap", "av"])
    return {rid: (g.set_index("tick").gap.to_dict(), g.set_index("tick").av.to_dict())
            for rid, g in frame.groupby("run_id")}


def simulate(job):
    rid, mode = job
    gaps, av = observations()[rid]
    tape = signals(3)[rid]
    bot.AHEAD = 3
    timer = Delay({"leg1":"wait1", "leg_adaptive":"adaptive"}.get(mode, mode))
    protected, legs = {}, {}
    ticks, held, proposals = [], set(), {}
    seen = set()

    def update(t, curve, announced):
        if t >= 75 and 1 <= t % 75 <= 14 and t in tape:
            assert abs(curve-tape[t]["curve"]) < 1e-9
            return tape[t]["mlp"]
        return curve

    def plan(t, sec, snap, vols):
        if t in protected:
            return protect(*protected[t], t, sec, snap, vols)
        if t in held:
            return hedge_only(t, sec, snap, vols)
        batches, delta = bot.plan(t, sec, snap, vols)
        if t in seen:
            return batches, delta
        seen.add(t)
        before = snap[5]
        after = before.copy()
        for batch in batches:
            for name, quantity, _ in batch:
                if name != "RTM":
                    after[bot.OPTS.index(name)] += quantity
        size, removed, added = rotation(before, after)
        vega = bot.bs(snap[0], bot.STRIKE, (300-t)/bot.YEAR, vols[1], bot.CALL)[2]
        ok = size >= 100 and continuing(gaps, t, vols[0]-av.get(t, np.nan), removed@vega)
        if mode == "baseline":
            proposals[t] = dict(tick=t, forecast=vols[0], proposed=size, eligible=int(ok),
                                **dict(zip(bot.OPTS, before)),
                                **{"v"+k: v for k,v in zip(bot.OPTS, vega)})
        if mode == "positive_pair":
            if ok and 4 <= t%75 <= 14:
                fair = bot.bs(snap[0], bot.STRIKE, (300-t)/bot.YEAR, vols[0], bot.CALL)[0]
                pair = positive_pair(gaps[t], removed, added, 100*(fair-snap[2]), 100*snap[3]+snap[4])
                if pair is not None:
                    i, _ = pair
                    protected[t] = i, np.sign(removed[i])
                    return protect(*protected[t], t, sec, snap, vols)
        elif mode.startswith("leg"):
            week = t // 75
            if ok and week not in legs and 4 <= t%75 <= 14:
                # Largest outgoing contribution aligned with convergence.
                i = int(np.argmax(-gaps[t]*removed*vega))
                legs[week] = i, np.sign(removed[i])
            if week in legs:
                i, direction = legs[week]
                ok = ok and direction*removed[i] > 0 and direction*gaps[t] < 0
            if timer.hold(t, ok):
                protected[t] = legs[week]
                return protect(*protected[t], t, sec, snap, vols)
        elif timer.hold(t, ok):
            held.add(t)
            return hedge_only(t, sec, snap, vols)
        return batches, delta

    record = ledger(rid, ticks)

    def observe(start, end, info, fills):
        record(start, end, info, fills)
        if start["tick"] in proposals:
            proposals[start["tick"]].update({"end"+k: q for k,q in info["option_positions"].items()})

    result = replay((rid, 3, "none"), update, data_dir=DATA, planner=plan, observe=observe)
    assert result["rejected"] == result["resting"] == 0
    assert abs(result["pnl"] - result["other"]) < 1
    frame = pd.DataFrame(ticks)
    assert abs(frame.pnl.sum()-result["pnl"]) < 1e-5
    assert not frame.loc[frame.tick.isin(held), "contracts"].any()
    held.update(protected)
    row = dict(run_id=rid, mode=mode, pnl=result["pnl"], contracts=result["contracts"],
               costs=(frame.fees+frame.spread).sum(), fines=result["fines"],
               drawdown=drawdown(frame.pnl.tolist()), held=len(held),
               hold_ticks=" ".join(str(t) for t in sorted(held)),
               discrepancy=abs(result["pnl"]-result["other"]))
    return row, proposals


def save_positions(proposals):
    pd.concat([pd.DataFrame(data.values()).assign(run_id=rid)
               for rid, data in proposals.items()], ignore_index=True).to_parquet(LOCAL/"rotations.parquet")


def main():
    ids = splits()["validation"]
    ref = pd.read_csv(OUT/"episodes.csv")
    ref = ref[(ref.horizon==3) & (ref.model=="mlp") & (ref.window=="next14") &
              (ref.alpha==1)].set_index("run_id").loc[ids]
    EXPORT.mkdir(exist_ok=True, parents=True)
    rows = []
    with ProcessPoolExecutor(4) as pool:
        for mode in MODES:
            proposals = {}
            for rid, (row, data) in zip(ids, pool.map(simulate, [(i, mode) for i in ids])):
                rows.append(row)
                proposals[rid] = data
            frame = pd.DataFrame(rows)
            current = frame[frame["mode"]==mode].set_index("run_id").loc[ids]
            if mode == "baseline":
                np.testing.assert_allclose(current.pnl, ref.pnl, atol=.01, rtol=0)
                np.testing.assert_allclose(current.costs, ref.fees+ref.spread, atol=.01, rtol=0)
                save_positions(proposals)
            print(mode, current.pnl.mean(), current.held.sum(), flush=True)
    pending = EXPORT/".episodes.tmp"
    frame.to_csv(pending, index=False, float_format="%.8f")
    pending.replace(EXPORT/"episodes.csv")


if __name__ == "__main__":
    main()
