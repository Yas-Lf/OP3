"""Offline evaluation of the bundled OP3 strategy. No REST calls."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import numpy as np
from op3_env import (OP3Env, Trade, OPTIONS, DATA_DIR, OPTION_GROSS_LIMIT,
                     OPTION_NET_LIMIT, RTM_LIMIT, OPTION_MAX_TRADE, RTM_MAX_TRADE)

ROOT = Path(__file__).resolve().parents[2]
from algorithm.bots import op3_bot_v3 as bot
from algorithm.op3sim.engine import Recordings, Sim
from functools import lru_cache


class Account(OP3Env):
    def _hedge_orders(self, positions):
        return []  # The strategy sends its own RTM orders.

    def execute(self,k,q):
        if k=="RTM":
            if not 0<abs(q)<=RTM_MAX_TRADE or abs(self._rtm+q)>RTM_LIMIT:
                return False
            self._fill_rtm(q)
        else:
            pos=self._pos.copy()
            pos[OPTIONS.index(k)]+=q
            if (not 0<abs(q)<=OPTION_MAX_TRADE or abs(pos.sum())>OPTION_NET_LIMIT
                    or abs(pos).sum()>OPTION_GROSS_LIMIT):
                return False
            self._fill_option(Trade(k,"buy" if q>0 else "sell",abs(q)))
        return True


@lru_cache(None)
def inputs(data_dir=DATA_DIR):
    return (Recordings(),pd.read_parquet(data_dir/"news.parquet").sort_values("news_id"),
            pd.read_parquet(data_dir/"ticks.parquet").set_index(["run_id","tick"]).news_count)


def replay(job, forecast=None, *, data_dir=DATA_DIR, planner=None, observe=None):
    rid,attempts,delay=job
    recordings,news,counts=inputs(data_dir)
    shadow=Sim(recordings.load(recordings.ids.index(rid)))
    counts=counts.loc[rid].to_dict()
    news=news[news.run_id==rid].rename(columns={"stamped_tick":"tick"}).to_dict("records")
    env=Account(data_dir=data_dir)
    state=env.reset(rid)
    model=bot.Model()
    var={}
    seen=orders=rtms=active=over=peak=rejected=resting=repeat_ticks=0
    fines=0.
    previous=None
    contracts=0
    for t in range(300):
        n=0
        fills=[]
        assert shadow.tick==t
        if t>=state["tick"]:
            assert state["tick"]==t and state["usable"]==shadow.tradable
            if state["usable"] and t<=298:
                # Never expose the full tape, future news, run ID or settlement to the bot.
                while seen<len(news) and seen<counts.get(t-int(delay!="none"),0):
                    item=news[seen]
                    if max(item["tick"],item["first_seen_tick"])+int(delay!="none")>t:
                        break
                    assert item["seen_live"]
                    bot.read_news([{k:item[k] for k in ("tick","headline","body","news_id")}],var)
                    seen+=1
                sec={}
                for k in ["RTM"]+bot.OPTS:
                    quote=state["rtm"] if k=="RTM" else state["options"][k]
                    other=shadow.quote(k)
                    assert (other.bid,other.ask)==(quote["bid"],quote["ask"])
                    sec[k]=dict(bid=quote["bid"],ask=quote["ask"],trading_fee=.01 if k=="RTM" else 1.)
                previous,current=sec,previous
                plan_tick=t
                if delay=="quotes_news":
                    sec=current
                    plan_tick=previous_tick if current else -1
                    previous_tick=t
                for attempt in range(attempts if sec and t-plan_tick<=1 else 0):
                    for k in sec:
                        sec[k]["position"]=env._rtm if k=="RTM" else env._pos[OPTIONS.index(k)]
                    snap=bot.snapshot(sec)
                    if not var or snap is None:
                        break
                    if attempt==0:
                        vols=model.update(plan_tick,snap[0],snap[2],var)
                        if forecast is not None:
                            vols=(forecast(plan_tick,vols[0],model.ann),vols[1])
                    batches,_=(planner or bot.plan)(plan_tick,sec,snap,vols)
                    if not batches:
                        break
                    repeat_ticks+=int(attempt==1)
                    for batch in batches:
                        for k,q,limit in batch:
                            q=int(q)
                            o=shadow.order(k,"BUY" if q>0 else "SELL",abs(q),limit)
                            if o.status=="OPEN":
                                shadow.cancel(o.id)
                                resting+=1
                                continue
                            filled=env.execute(k,q)
                            assert filled==(o.status=="TRANSACTED"),(o,k,q)
                            if observe and filled:
                                fills.append((k,q))
                            if not filled:
                                rejected+=1
                            elif k=="RTM":
                                rtms+=1
                            else:
                                n+=1
                                contracts+=abs(q)
            orders+=n
            peak=max(peak,n)
            active+=int(n>0)
            over+=int(n>10)
            before=state
            state,_,done,info=env.step(None)
            if observe:
                observe(before,state,info,fills)
            fines+=info["delta_fine"]
        shadow._advance()
    assert done and shadow.done
    return dict(run_id=rid,contracts=contracts,delay=delay,attempts=attempts,pnl=info["settlement"]["nlv"],other=shadow.nlv,
                fines=fines,other_fines=shadow.fines,orders=orders,rtms=rtms,active=active,
                over_ten=over,peak=peak,rejected=rejected,resting=resting,replans=repeat_ticks,news=seen)


if __name__=="__main__":
    ids=json.loads((ROOT/"results/phase_1/manifest.json").read_text())["splits"]["validation"]
    out=ROOT/"results/benchmark_v3"
    out.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        for attempts,delay in [(1,"news"),(1,"quotes_news"),(3,"none"),(1,"none")]:
            rows=[]
            for row in pool.map(replay,[(rid,attempts,delay) for rid in ids]):
                rows.append(row)
                print(attempts,len(rows),round(row["pnl"]),round(row["other"]),flush=True)
            pd.DataFrame(rows).to_csv(out/f"plans_{attempts}_{delay}.csv",index=False)
