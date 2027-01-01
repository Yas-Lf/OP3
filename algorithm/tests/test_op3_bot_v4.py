"""Run: python -m pytest tests/test_op3_bot_v4.py   (needs pytest, numpy and scipy)"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "bots")]
import op3_bot_v4 as bot
from backtest import play
from op3sim.engine import Recordings


def market(t, old, new, shock, end, jitter=0.0):
    """Option mids at tick t of the run when implied vol follows the formula exactly."""
    u = t % bot.WEEK
    blend = old + (new - old) * min(1, u / 15)
    vol = new + max(0, 1 - u / end) * (blend * (1 + shock + jitter) - new)
    return vol, bot.bs(50.2, bot.STRIKE, (bot.END - t) / bot.YEAR, np.repeat(np.broadcast_to(vol, 5), 2), bot.CALL)[0]


@pytest.mark.parametrize("shock", [.3, -.3])
@pytest.mark.parametrize("end", [42, 60, 72])
def test_the_model_finds_the_path_of_implied_vol(shock, end):
    rng, model, var = np.random.default_rng(1), bot.Model(), {0: .20, 1: .30}
    for t in range(76, 106):
        model.update(t, 50.2, market(t, .20, .30, shock, end, rng.uniform(-.1, .1, 5))[1], var)
    ahead = model.predict(30)[:, 0]
    true = [market(105 + h, .20, .30, shock, end)[0] for h in range(len(ahead))]
    assert model.shock == shock
    assert abs(ahead[1:] - true[1:]).max() < .008           # 0.8 vol point


def test_late_news_gives_the_same_view_as_news_on_time():
    late, on_time = bot.Model(), bot.Model()
    for t in range(76, 90):
        mid = market(t, .20, .30, .3, 60)[1]
        a, _ = late.update(t, 50.2, mid, {0: .20, 1: .26 if t < 85 else .30})
        b, _ = on_time.update(t, 50.2, mid, {0: .20, 1: .30})
    assert np.allclose(a, b)


def test_chances_add_up():
    assert np.allclose(bot.NEXT.sum(1), 1) and np.isclose(bot.KEEP.sum(), 1)


def test_a_recorded_run_has_no_refused_order():
    recordings = Recordings()
    result = play(bot, recordings.load(recordings.select("train")[0]))
    assert result["rejected"] == 0 and result["pnl"] > 0
