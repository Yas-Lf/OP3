"""Phase 4D–G. Screen isolated optimizer changes, then replay matched validation markets."""
import argparse
import importlib.util
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from algorithm.op3sim.engine import Sim
from control_inputs import CACHE, DEST, OUT, bot, cohorts, market, prepare


class Setting(NamedTuple):
    gross: int = 2500
    exit_share: float = .25
    band: int = 6000
    horizon: int = 3
    scale: float = 1.
    drift: bool = True


FIXED = {
    "base":Setting(), "cap50":Setting(1250), "cap75":Setting(1875),
    **{f"exit{i}":Setting(exit_share=i/100) for i in (0,50,75,100)},
    **{f"band{i}":Setting(band=i) for i in (0,2000,4000,7000)},
    "h1":Setting(horizon=1), "h5":Setting(horizon=5),
    "edge75":Setting(scale=.75), "edge125":Setting(scale=1.25),
    "no_drift":Setting(drift=False)
}
ADAPT = ("reserve","reserve_force","confidence","opportunity","risk",
         "dynamic_band","dynamic_horizon","dynamic_edge","dynamic_exit")
MENU = tuple(FIXED)+ADAPT


def select(name, t, data, gross, vega):
    if name in FIXED:
        return FIXED[name]
    age = t%75
    early = t>=75 and 1<=age<=14
    if name=="dynamic_horizon":
        return Setting(horizon=(1 if age<=5 else 3) if early else 5)
    if name=="dynamic_band":
        return Setting(band=2000 if early or abs(vega)>4000 else 6000)
    if name=="dynamic_exit":
        return Setting(exit_share=0 if early else .5)
    if name=="dynamic_edge":
        return Setting(scale=.75 if data["error"]>1 else (1.25 if early else 1.))
    if name in ("reserve","reserve_force"):
        reduce = t<225 and age>=70
    elif name=="confidence":
        reduce = data["error"]>1
    elif name=="risk":
        reduce = abs(vega)>4000
    elif name=="opportunity":
        reduce = data["edge"]<5
    else:
        raise ValueError(name)
    # A new-exposure limit cannot force liquidation. The paired forced variant can.
    cap = 1875 if name=="reserve_force" else max(1875,gross)
    return Setting(gross=cap if reduce else 2500)


def planner(tape):
    # Isolate strategic settings from the reference module, including inside worker processes.
    spec = importlib.util.spec_from_file_location("research_v3",bot.__file__)
    strategy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(strategy)
    for t,d in tape.items():
        S,rs,mid,half,fee = d["snap"]
        T = (300-t)/bot.YEAR
        _,d["delta"],d["vega"] = bot.bs(S,bot.STRIKE,T,d["own"],bot.CALL)
        fair = bot.bs(S,bot.STRIKE,T,d["forecasts"][3],bot.CALL)[0]
        d["edge"] = max(100*(abs(fair-mid)-half)-fee)

    @lru_cache(maxsize=4500)
    def plan(t, positions, shares, cfg):
        d = tape[t]
        x = np.array(positions,float)
        strategy.GROSS, strategy.EXIT_SHARE, strategy.BAND = cfg.gross, cfg.exit_share, cfg.band
        price = d["forecasts"][cfg.horizon]
        S,rs,mid,half,fee = d["snap"]
        # Scale only the fair-value term in the LP, holding spreads and fees fixed.
        if cfg.scale!=1:
            fair = bot.bs(S,bot.STRIKE,(300-t)/bot.YEAR,price,bot.CALL)[0]
            mid = mid+(1-cfg.scale)*(fair-mid)
        shadow = []
        def solve(c, **kwargs):
            if not cfg.drift:
                drift = .1*np.sign(50-S)*max(0,abs(S-50)-2)
                c[20:30] += drift*100*d["delta"]
                c[30:40] -= drift*100*d["delta"]
                c[40] += drift
                c[41] -= drift
            solution = linprog(c,**kwargs)
            assert solution.success
            shadow.append(tuple(-solution.ineqlin.marginals[:3]))
            return solution
        strategy.linprog = solve
        batches,_ = strategy.plan(t,d["sec"],(S,rs,mid,half,fee,x,shares),(price,d["own"]))
        return batches,shadow[0]
    return plan


class Replay:
    """One complete path. Use actual fills and settlement from the bundled simulator."""
    def __init__(self, run, tape, plan, policy):
        self.sim = Sim(run)
        self.tape, self.plan, self.policy = tape, plan, policy
        self.stats = Counter()
        self.options = self.shares = self.extra = self.stock_move = 0.
        self.regimes = Counter()
        self.positions = []

    def send(self, k, q, limit):
        s = self.sim
        order = s.order(k,"BUY" if q>0 else "SELL",abs(int(q)),limit)
        if order.status=="OPEN":
            s.cancel(order.id)
            self.stats["expired"] += 1
        elif order.status=="REJECTED":
            self.stats["rejected"] += 1
        else:
            assert order.filled==abs(q)
            spread = abs(order.fill_price-s.quote(k).mid)*abs(q)
            if k=="RTM":
                self.shares += spread+.01*abs(q)
            else:
                self.options += 100*spread+abs(q)
                self.stats["contracts"] += abs(q)

    def start(self,t):
        pass

    def execute(self,t,attempt,batches):
        for batch in batches:
            for order in batch:
                self.send(*order)
        return True

    def inventory(self):
        return tuple(self.sim.positions[k] for k in bot.OPTS)

    def play(self):
        s, stats = self.sim,self.stats
        peak = dd = 0.
        for t in range(300):
            assert s.tick==t
            before = s.nlv-self.extra
            spot = s.rtm.mid
            self.start(t)
            if t in self.tape:
                d = self.tape[t]
                assert s.tradable
                vega = d["vega"]@self.inventory()
                cfg = select(self.policy,t,d,s.option_gross,vega)
                stats["decisions"] += 1
                stats["changed_setting"] += cfg!=Setting()
                for attempt in range(3):
                    batches,m = self.plan(t,self.inventory(),s.positions["RTM"],cfg)
                    if attempt==0:
                        stats["gross_value"] += m[0]>1e-7
                        stats["net_value"] += max(m[1:])>1e-7
                    if not batches or not self.execute(t,attempt,batches):
                        break
                stats["gross_full"] += s.option_gross==2500
                stats["net_full"] += abs(s.option_net)==1000
                stats["gross"] += s.option_gross
                stats["abs_vega"] += abs(d["vega"]@self.inventory())
            self.positions.append(self.inventory())
            shares = s.positions["RTM"]
            s._advance()
            self.stock_move += shares*((s.settlement if s.done else s.rtm.mid)-spot)
            after = s.nlv-self.extra
            peak = max(peak,after)
            dd = max(dd,peak-after)
            label = "week1" if t<75 else ("news" if t%75<=14 else "regular")
            self.regimes[label] += after-before
        assert s.done and not s.open_orders and abs(sum(self.regimes.values())-after)<1e-5
        assert not any(s.positions.values())
        if type(self) is Replay:
            assert stats["rejected"]==stats["expired"]==0
        return dict(run_id=s.run_id,policy=self.policy,pnl=after,drawdown=dd,
                    option_cost=self.options+self.extra,hedge_cost=self.shares,stock_move=self.stock_move,
                    fines=s.fines,breaches=s.breach_ticks,**stats,**self.regimes)


def evaluate(rid):
    run,tape = market(rid)
    plan = planner(tape)
    rows = []
    for name in MENU:
        trader = Replay(run,tape,plan,name)
        row = trader.play()
        positions = np.array(trader.positions)
        if name=="base":
            ref = positions
        row["different_ticks"] = int(np.any(ref!=positions,axis=1).sum())
        rows.append(row)
    return rows


def run_group(pool, ids, label, worker):
    rows = []
    for i,group in enumerate(pool.map(worker,ids),1):
        rows.extend(group)
        if i%5==0 or i==len(ids):
            print(label,i,"/",len(ids),flush=True)
    frame = pd.DataFrame(rows)
    if label=="validation":
        check(frame)
    pending = DEST/f".{label}.tmp"
    frame.to_csv(pending,index=False,float_format="%.8f")
    pending.replace(DEST/f"{label}.csv")
    return frame


def check(frame):
    ref = pd.read_csv(OUT/"episodes.csv")
    ref = ref[(ref.model=="mlp")&(ref.window=="next14")&(ref.alpha==1)]
    for h,name in [(1,"h1"),(3,"base"),(5,"h5")]:
        truth = ref[ref.horizon==h].set_index("run_id")
        g = frame[frame.policy==name].set_index("run_id").loc[truth.index]
        assert len(g)==84
        np.testing.assert_allclose(g.pnl,truth.pnl,rtol=0,atol=1)
        np.testing.assert_allclose(g.option_cost+g.hedge_cost,truth.fees+truth.spread,rtol=0,atol=.01)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--prepare",action="store_true")
    args = parser.parse_args()
    DEST.mkdir(parents=True,exist_ok=True)
    if args.prepare or not CACHE.exists():
        prepare()
    ids = cohorts()
    with ProcessPoolExecutor(args.workers) as pool:
        screen = run_group(pool,ids["screen"],"screen",evaluate)
        print(screen.groupby("policy").pnl.mean().sort_values(),flush=True)
        run_group(pool,ids["validation"],"validation",evaluate)
