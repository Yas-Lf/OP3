"""Phase 4D–G rules and simulator invariants. No local forecasts needed."""
import numpy as np
import pytest
from algorithm.op3sim.engine import Sim
from control_study import FIXED, Setting, bot, planner, select
from execution_stress import Execution, Shock, outcome


@pytest.mark.parametrize("name", ["reserve","confidence","opportunity","risk"])
def test_limits_only_block_gross_expansion(name):
    data = {"edge":2,"error":2}
    for gross in (1000,2200,2500):
        assert select(name,74,data,gross,4500).gross==max(gross,1875)
    assert select("reserve_force",74,data,2200,0).gross==1875
    assert select("reserve",75,data,2200,0).gross==2500
    assert select("reserve",298,data,2200,0).gross==2500


def test_regime_and_unknown_error():
    d = {"error":np.nan}
    assert select("confidence",80,d,0,0)==Setting()
    assert [select("dynamic_horizon",t,d,0,0).horizon for t in (4,75,76,80,81,89,90)]==[5,5,1,1,3,3,5]
    assert select("dynamic_band",75,d,0,-4500).band==2000


def test_execution_shocks_have_disjoint_ranges():
    shock = Shock(.1,.05,.05)
    assert [outcome(u,-51,shock) for u in (.02,.07,.12,.24)]==[
        ("miss",0),("late",-51),("partial",-25),("full",-51)]
    assert outcome(.12,1,shock)==("partial",1)


def snapshot():
    return dict(snap=(50.,.02,np.ones(10),np.full(10,.01),np.ones(10)),
                sec={k:dict(ask=1.01,bid=.99) for k in bot.OPTS},
                own=np.full(10,.25),forecasts={1:.22,3:.25,5:.27})


def test_solver_isolation_and_unchanged_reference():
    d = snapshot()
    f = planner({86:d})
    positions = (0,)*10
    expected = bot.plan(86,d["sec"],(*d["snap"],np.zeros(10),0),(.25,d["own"]))[0]
    for name in ("cap50","band0","exit100","edge75","no_drift"):
        batches,_ = f(86,positions,0,FIXED[name])
        if name=="cap50":
            assert sum(abs(q) for b in batches for k,q,_ in b if k!="RTM")<=1250
    assert (bot.GROSS,bot.BAND,bot.EXIT_SHARE)==(2500,6000,.25)
    assert f(86,positions,0,Setting())[0]==expected


@pytest.fixture
def account():
    # Minimal market with only the necessary keys for fill routing.
    from algorithm.op3sim.engine import OPTIONS
    run = dict(id="a"*32,quality="complete",usable=[True]*3,
               quotes=[[[99,101,100] for _ in OPTIONS]]*3,rtm=[[4999,5001,5000]]*3,
               delta=[[.1]*10]*3,delta_announced=[[.1]*10]*3)
    from collections import Counter
    e = Execution.__new__(Execution)
    e.sim = Sim(run)
    e.options = e.shares = e.extra = 0.
    e.stats = Counter()
    e.pending = []
    e.shock = Shock(delay=1,slippage=.25)
    e.draws = np.zeros((3,4))
    e.start(0)
    return e


def test_delayed_limits_cancel_or_fill_once(account):
    e = account
    k = bot.OPTS[0]
    e.execute(0,0,[[(k,100,1.01),(k,100,.99)]])
    assert e.sim.positions[k]==0 and e.extra==0
    e.sim._advance()
    e.start(1)
    assert e.sim.positions[k]==100 and e.extra==25 and e.stats["expired"]==1
    assert not e.pending and not e.sim.open_orders


def test_batch_budget_shared_across_attempts(account):
    e = account
    e.shock = Shock(batches=2)
    e.start(0)
    k = bot.OPTS[0]
    batch = [(k,100,1.01)]
    assert e.execute(0,0,[batch])
    assert not e.execute(0,1,[batch,batch])
    assert e.sim.positions[k]==200


def test_hindsight_must_select_a_complete_market_path():
    import pandas as pd
    from control_report import completeness, paired_menu
    paths = pd.DataFrame({"run_id":["a","b"],"policy":["base"]*2,
                          "week1":[20.,5.],"news":[-5.,-1.],"regular":[1.,4.],"pnl":[16.,8.]})
    completeness(paths,["a","b"],["base"])
    with pytest.raises(AssertionError):
        completeness(pd.concat([paths,paths]),["a","b"],["base"])
    x = paired_menu(pd.DataFrame({("repair","base"):[1.,2.],("combined","base"):[0.,0.]}))
    assert x["repair","base"]["gain"]==1.5 and x["combined","base"]["sim_high"]==0


def test_partial_fill_charges_actual_amount(account):
    e = account
    e.shock = Shock(partial=1,slippage=.25)
    e.execute(0,0,[[(bot.OPTS[0],-51,.99)]])
    assert e.sim.positions[bot.OPTS[0]]==-25
    assert e.extra==6.25 and e.stats["contracts"]==25


def test_hold_window_shared_by_replans():
    from switch_replay import Delay
    timer = Delay("wait1")
    assert timer.hold(79,True) and timer.hold(79,True)
    assert not timer.hold(80,True)
