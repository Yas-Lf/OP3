"""Fast regression checks. The full audit runs separately against trusted local artifacts."""
import numpy as np
import pandas as pd
import pytest

from forecast_report import paired, simultaneous, weights


def test_bootstrap_uses_whole_paired_markets():
    a=np.array([100.,80.,-50.,900.])
    b=a+8
    w=weights(len(a))
    stats=paired(b-a,w)
    assert stats["ci_low"] == stats["ci_high"] == 8
    assert stats["wins"]==4
    lo,hi=simultaneous(np.column_stack((a-a,b-a)),w)
    np.testing.assert_allclose(lo,[0,8])
    np.testing.assert_allclose(hi,[0,8])


def test_joint_interval_accounts_for_menu():
    d=np.array([[-1.,8.,0.],[2.,1.,0.],[1.,5.,0.],[12.,-3.,0.]])
    w=weights(len(d))
    low,high=simultaneous(d,w)
    single_low,single_high=simultaneous(d[:,:1],w)
    assert low[0]<=single_low[0] and high[0]>=single_high[0]
    assert low[-1]==high[-1]==0


def test_timing_and_holding_windows():
    from forecast_replay import WINDOWS,period
    for t in (75,150,225):
        ticks=[i for i in range(t,t+75) if period(i) in WINDOWS["next14"]]
        assert ticks==list(range(t+1,t+15))
    assert period(74)=="week1" and period(299)=="settlement"


def test_no_future_label_or_missing_quote_gate():
    from forecast_features import dataset
    from forecast_train import EXCLUDE
    d=pd.DataFrame(dict(run_id=["A"]*8,tick=[72,73,74,75,76,77,298,299],
                        elapsed=[72,73,74,0,1,2,73,74],iv=np.arange(8.)/10,
                        curve1=.15,curve3=.2,curve5=.25))
    original=dataset(d,1).set_index("tick")
    assert list(original.index)==[72,73,75,76,77]
    assert np.isnan(original.loc[75,"matured_error"])
    assert original.loc[76,"matured_error"]==pytest.approx(.25)
    changed=dataset(d[d.tick!=77],1).set_index("tick")
    assert np.isnan(changed.loc[76,"target"])
    cols=sorted(set(original)-EXCLUDE)
    pd.testing.assert_frame_equal(original.loc[:76,cols],changed.loc[:76,cols])


def test_drawdown_counts_initial_loss_and_recovery():
    from forecast_finance import drawdown
    assert drawdown([-5,10,-4,-3,12])==7
    assert drawdown([-9,3,8])==9
    assert drawdown([2,1,10])==0
