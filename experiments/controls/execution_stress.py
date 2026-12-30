"""Phase 4F. Matched synthetic execution shocks on historical quotes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from typing import NamedTuple

import numpy as np
import pandas as pd

from control_study import DEST, FIXED, ADAPT, MENU, Replay, bot, cohorts, market, planner, run_group
from profit_periods import hedge_only
from switch_replay import Delay, rotation, continuing, positive_pair, protect, observations


class Shock(NamedTuple):
    partial: float = 0
    miss: float = 0
    delay: float = 0
    batches: int = 120
    slippage: float = 0
    repair: bool = False


SCENARIOS = {
    "clean":Shock(), "partial":Shock(partial=.1), "miss":Shock(miss=.05),
    "late":Shock(delay=.05), "batch1":Shock(batches=1), "batch3":Shock(batches=3),
    "combined":Shock(.1,.05,.05,3,.25), "repair":Shock(.1,.05,.05,3,.25,True)
}
SEEDS = (41,42,43)


def outcome(u, q, shock):
    if u<shock.miss:
        return "miss",0
    if u<shock.miss+shock.delay:
        return "late",q
    if u<shock.miss+shock.delay+shock.partial:
        return "partial",int(np.sign(q))*max(1,abs(q)//2)
    return "full",q


def selected(frame):
    assert set(frame.run_id)==set(cohorts()["screen"])
    assert not frame.duplicated(["run_id","policy"]).any()
    assert len(frame)==len(MENU)*67 and set(frame.policy)==set(MENU)
    means = frame.groupby("policy").pnl.mean()
    return tuple(means.loc[list(group)].idxmax() for group in (FIXED,ADAPT))


class Execution(Replay):
    def __init__(self,run,tape,plan,policy,name,seed):
        self.rule = policy
        self.shock = SCENARIOS[name]
        self.gaps,self.av = observations()[run["id"]]
        self.timer = Delay("wait1")
        self.pending = []
        self.pin = None
        # Randomness belongs to the fill process, indexed by market, tick and order ordinal.
        rng = np.random.default_rng([seed,int(run["id"][:8],16)])
        self.draws = rng.random((300,512))
        self.raw = plan
        super().__init__(run,tape,self.propose,policy if policy in MENU else "base")
        self.stats.update(dict.fromkeys(("miss","late","partial","expired","rejected",
                                          "repairs","held","capped","full"),0))

    def propose(self,t,positions,shares,cfg):
        batches,dual = self.raw(t,positions,shares,cfg)
        if self.rule in MENU:
            return batches,dual
        d = self.tape[t]
        x = np.array(positions,float)
        snap = (*d["snap"],x,shares)
        vols = d["forecasts"][3], d["own"]
        if self.ordinal==0 and not self.planned:
            self.planned = True
            after = x.copy()
            for batch in batches:
                for k,q,_ in batch:
                    if k!="RTM":
                        after[bot.OPTS.index(k)] += q
            size,removed,added = rotation(x,after)
            ok = size>=100 and continuing(self.gaps,t,vols[0]-self.av.get(t,np.nan),removed@d["vega"])
            if self.rule=="wait1" and self.timer.hold(t,ok):
                self.pin = "all"
            if self.rule=="positive_pair" and ok and 4<=t%75<=14:
                fair = bot.bs(snap[0],bot.STRIKE,(300-t)/bot.YEAR,vols[0],bot.CALL)[0]
                pair = positive_pair(self.gaps[t],removed,added,100*(fair-snap[2]),100*snap[3]+snap[4])
                if pair is not None:
                    self.pin = pair[0],np.sign(removed[pair[0]])
            self.stats["held"] += self.pin is not None
        if self.pin=="all":
            return hedge_only(t,d["sec"],snap,vols)[0],dual
        if self.pin is not None:
            return protect(*self.pin,t,d["sec"],snap,vols)[0],dual
        return batches,dual

    def fill(self,k,q,limit):
        old = self.sim.positions[k]
        self.send(k,q,limit)
        actual = self.sim.positions[k]-old
        if k!="RTM":
            self.extra += abs(actual)*self.shock.slippage
        return actual

    def start(self,t):
        self.budget = self.shock.batches
        self.pin = None
        self.ordinal = 0
        self.planned = False
        # Delayed limits get one attempt at the next tick, before the fresh plan.
        for order in self.pending:
            if self.sim.tradable and t<=298:
                self.fill(*order)
            else:
                self.stats["expired"] += 1
        self.pending.clear()

    def execute(self,t,attempt,batches):
        affected = False
        for batch in batches:
            if not self.budget:
                self.stats["capped"] += 1
                break
            self.budget -= 1
            for k,q,limit in batch:
                if k=="RTM":
                    self.fill(k,q,limit)
                    continue
                kind,n = outcome(self.draws[t,self.ordinal],int(q),self.shock)
                self.ordinal += 1
                self.stats[kind] += 1
                if kind=="late":
                    self.pending.append((k,q,limit))
                    affected = True
                elif not n or self.fill(k,n,limit)!=q:
                    affected = True
        if self.shock.repair and (affected or not self.budget):
            # Correct only after seeing actual fills. No extra option orders or future deltas.
            d = self.tape[t]
            snap = (*d["snap"],np.array(self.inventory()),self.sim.positions["RTM"])
            orders,_ = hedge_only(t,d["sec"],snap,(d["forecasts"][3],d["own"]))
            for batch in orders:
                for order in batch:
                    self.fill(*order)
                    self.stats["repairs"] += 1
        return self.budget>0


def evaluate_stress(rid, leaders):
    run,tape = market(rid)
    plan = planner(tape)
    results = []
    for name in SCENARIOS:
        policies = ["base"]
        if leaders and name not in ("combined","repair"):
            continue
        seeds = SEEDS if name in ("partial","late","miss") else SEEDS[:1]
        if name=="clean":
            policies += ["wait1","positive_pair"]
        if name in ("combined","repair"):
            policies = leaders or ["base","wait1","positive_pair"]
            seeds = SEEDS
        for policy in policies:
            for seed in seeds:
                trader = Execution(run,tape,plan,policy,name,seed)
                row = trader.play()
                assert not trader.pending
                row.update(policy=policy,scenario=name,seed=seed,slippage=trader.extra)
                results.append(row)
    return results


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--stage",choices=["reference","leaders","both"],default="both")
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        if args.stage!="leaders":
            run_group(pool,cohorts()["validation"],"execution",partial(evaluate_stress,leaders=()))
        if args.stage!="reference":
            leaders = tuple(p for p in selected(pd.read_csv(DEST/"screen.csv")) if p!="base")
            print("Frozen training challengers",leaders,flush=True)
            run_group(pool,cohorts()["validation"],"challengers",partial(evaluate_stress,leaders=leaders))
