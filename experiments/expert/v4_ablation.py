"""Offline one-plan V4 sensitivity study. Run via python op3.py v4_ablation."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from time import process_time_ns
from types import ModuleType
from unittest.mock import patch
import hashlib
import numpy as np
import pandas as pd
import benchmark_v3 as bench
from profit_periods import DATA, splits
from forecast_report import paired, simultaneous, weights

OUT = bench.ROOT/"results/v4_ablation"
SOURCE = bench.ROOT/"algorithm/bots/op3_bot_v4.py"
# Guard each edit against source drift. The live entry point never runs.
EDITS = {
    "base": [],
    "no_blend":[("self.blend = old + (new - old) * np.minimum(1, t / 15)", "self.blend = np.full(WEEK,new)")],
    "no_shock":[("if self.shock is None: self.shock = SHOCK if k[ok].mean() >= self.blend[t] else -SHOCK",
                 "self.shock = 0.")],
    "no_jump":[("return .6 * jump + .4 * bs", "return bs")],
    "raw_iv":[("v = np.sqrt((np.maximum(iv, .02) ** 2 * (T - h) + (REALIZED * new) ** 2 * h) / T)", "v = iv")],
    "unit_realized":[("REALIZED = 0.97","REALIZED = 1.0")],
    "common":[("iv, h = self.predict(u)[1:]", "iv, h = np.repeat(self.predict(u)[1:].mean(1,keepdims=True),5,axis=1)")],
    "fixed_end":[("ENDS = np.arange(33, 77, 1.5)", "ENDS = np.array([62.])")],
    "coarse":[("ENDS = np.arange(33, 77, 1.5)", "ENDS = np.arange(33, 77, 6.)")],
    "no_bumps":[("SIZE_AHEAD = np.array", "SIZE, NEXT = np.zeros(1), np.ones((1,1))\nSIZE_AHEAD = np.array")],
    "prior_only":[],
    "one_tick":[("AHEAD = 8","AHEAD = 1")],
    "three_ticks":[("AHEAD = 8","AHEAD = 3")],
    "five_only":[("KEEP[-1] = HOLD ** (AHEAD - 1)", "KEEP[:] = 0; KEEP[4] = 1")],
    "equal_weights":[("KEEP[-1] = HOLD ** (AHEAD - 1)", "KEEP[:] = 1/AHEAD")],
    "exit25":[("EXIT_SHARE = 0.20","EXIT_SHARE = 0.25")],
    "charge_exit":[("if t < LAST_TRADE - 1 else 0)", "if t < LAST_TRADE - 1 else 1)")],
}


@lru_cache(None)
def variant(name):
    text = SOURCE.read_text()
    if hashlib.sha256(text.encode()).hexdigest() != "49d7e9d6859f7a205a4974dbcc42769f82fd05a421e40ada4508608491bffb82":
        raise ValueError("V4 source changed. Review the interventions before running.")
    for old,new in EDITS[name]:
        assert text.count(old)==1,old
        text = text.replace(old,new)
    if name=="prior_only":
        # Keep the first shock inference but skip all Bayesian updates.
        i = text.index("        size = np.maximum(FADE")
        text = text[:i]+text[text.index("    def predict",i):]
    mod = ModuleType("study_"+name)
    exec(compile(text,str(SOURCE),"exec"),mod.__dict__)
    return mod


def play(job):
    rid,name = job
    mod = variant(name)
    times = []
    update = mod.Model.update
    def timed(*args):
        start = process_time_ns()
        view = update(*args)
        times.append((process_time_ns()-start)/1000)
        assert all(np.isfinite(x).all() for x in view)
        return view
    with patch.object(bench,"bot",mod), patch.object(mod.Model,"update",timed):
        res = bench.replay((rid,1,"none"),data_dir=DATA)
    assert abs(res["pnl"]-res["other"])<1 and res["rejected"]==res["resting"]==0
    return dict(run_id=rid,variant=name,pnl=res["pnl"],contracts=res["contracts"],
                fines=res["fines"],cpu_us=np.median(times),engine_diff=abs(res["pnl"]-res["other"]))


def summarize(frame,ids):
    pnl = frame.pivot(index="run_id",columns="variant",values="pnl").loc[ids,list(EDITS)]
    assert len(frame)==len(ids)*len(EDITS) and np.isfinite(pnl).all().all()
    differences = pnl.sub(pnl.base,axis=0)
    w = weights(len(ids))
    lo,hi = simultaneous(differences.values,w)
    rows = []
    for i,name in enumerate(EDITS):
        g = frame[frame.variant==name]
        rows.append(dict(variant=name,mean=g.pnl.mean(),contracts=g.contracts.mean(),
                         fines=g.fines.mean(),cpu_us=g.cpu_us.median(),sim_low=lo[i],sim_high=hi[i],
                         **paired(differences[name].values,w)))
    return pd.DataFrame(rows)


if __name__=="__main__":
    ids = splits()["validation"]
    print(hashlib.sha256(SOURCE.read_bytes()).hexdigest(),flush=True)
    for name in EDITS:
        variant(name)
    jobs = [(rid,name) for rid in ids for name in EDITS]
    np.random.default_rng(42).shuffle(jobs)
    rows = []
    with ProcessPoolExecutor(6) as pool:
        for i,row in enumerate(pool.map(play,jobs),1):
            rows.append(row)
            if i%100==0:
                print(i,len(jobs),flush=True)
    frame = pd.DataFrame(rows)
    summary = summarize(frame,ids)
    OUT.mkdir(exist_ok=True,parents=True)
    frame.to_csv(OUT/"markets.csv",index=False)
    summary.to_csv(OUT/"summary.csv",index=False)
    print(summary.round(1).to_string(index=False))
