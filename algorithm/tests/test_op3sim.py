"""Run: python -m pytest tests   (needs pytest)"""
import json
import random
import sys
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlencode

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from op3sim.engine import GREEKS, OPTIONS, SHARES, TICKERS, Recordings, Sim
from op3sim.server import serve
from op3sim.session import MAX, Playlist, Session


def flat_run(edit=None, unusable=()):
    """RTM 49.99/50.01, options 0.99/1.01, delta 0.5. Prices are in cents, as in the packed file."""
    run = {"id": "0" * 32, "quality": "complete", "news": [
        dict(news_id=1, tick=1, seen=1, kind="current_week", low=.25, high=.25, headline="a", body="b"),
        dict(news_id=2, tick=35, seen=36, kind="next_week_range", low=.1, high=.2, headline="c", body="d")]}
    run["usable"] = [t >= 1 and t not in unusable for t in range(300)]
    run["rtm"] = [[4999, 5001, 5000] if t else [0, 0, 0] for t in range(300)]
    run["quotes"] = [[[99, 101, 100] if t else [0, 0, 0] for _ in OPTIONS] for t in range(300)]
    for g in GREEKS:
        run[g] = [[0.5 if "delta" in g else 0.04] * len(OPTIONS) for _ in range(300)]
    if edit:
        edit(run)
    return run


def at(tick, run=None, **settings):
    sim = Sim(run or flat_run(), **settings)
    go(sim, tick)
    return sim


def go(sim, tick):
    while sim.tick < tick:
        sim._advance()


def finish(sim):
    while not sim.done:
        sim._advance()
    return sim.nlv


@pytest.fixture(scope="module")
def recordings():
    return Recordings()


# ---- account, by hand

def test_trade_and_hedge_by_hand():
    def move(run):
        for t in range(3, 300):
            run["rtm"][t] = [5009, 5011, 5010]
            run["quotes"][t] = [[107, 109, 108]] * 10
    sim = at(2, flat_run(move))
    assert sim.buy("RTM50C", 10).fill_price == 1.01
    assert sim.portfolio_delta == 500
    assert [o.quantity for o in sim.target("RTM", -500)] == [500]
    # 10 x 100 at 1.01, fee 10, then 500 shares sold at 49.99, fee 5
    assert sim.cash == pytest.approx(-1010 - 10 + 500 * 49.99 - 5) and sim.fees == 15
    assert sim.nlv == pytest.approx(-30) and sim.portfolio_delta == 0
    sim._advance()
    assert sim.nlv == pytest.approx(-30 + 80 - 50)


def test_settlement_pays_intrinsic_value():
    def end(run):
        run["rtm"][299] = [5099, 5101, 5100]
    sim = at(2, flat_run(end))
    sim.buy("RTM50C", 10), sim.sell("RTM52P", 5), sim.buy("RTM48P", 3), sim.sell("RTM", 700)
    go(sim, 299)
    cash = sim.cash
    assert finish(sim) == pytest.approx(cash + 1000 * 1 - 500 * 1 + 0 - 700 * 51)
    assert not any(sim.positions.values()) and sim.settlement == 51


def test_vwap_and_realized_through_a_flip():
    def move(run):
        for t in range(3, 300):
            run["rtm"][t] = [5109, 5111, 5110]
    sim = at(2, flat_run(move))
    sim.buy("RTM", 100)
    sim._advance()
    sim.buy("RTM", 100)
    assert sim.vwap["RTM"] == pytest.approx(50.56)
    sim.sell("RTM", 250)
    assert sim.realized["RTM"] == pytest.approx(200 * (51.09 - 50.56))
    assert sim.position("RTM") == -50 and sim.vwap["RTM"] == pytest.approx(51.09)


# ---- orders and limits

def test_refused_orders_change_nothing():
    sim = at(2)
    for ticker, n in (("RTM", 10_001), ("RTM50C", 101), ("RTM50C", 0), ("RTM50C", -5), ("RTM50C", 1.5)):
        o = sim.buy(ticker, n)
        assert o.status == "REJECTED" and o.reason
    with pytest.raises(ValueError):
        sim.buy("RTM53C", 1)
    assert sim.nlv == 0 and not any(sim.positions.values())


def test_position_limits():
    sim = at(2)
    for _ in range(10):
        assert sim.buy("RTM50C", 100).ok
    assert "net" in sim.buy("RTM51C", 1).reason
    for _ in range(15):
        assert sim.sell("RTM50P", 100).ok
    assert "gross" in sim.sell("RTM51C", 1).reason
    assert sim.sell("RTM50C", 100).ok                       # reducing is always possible
    assert len(sim.target("RTM", 50_000)) == 5
    assert "RTM limit" in sim.buy("RTM", 1).reason


def test_no_price_no_trade():
    sim = at(0, flat_run(unusable=[5]))
    assert not sim.tradable and sim.buy("RTM", 1).reason
    go(sim, 5)
    assert not sim.tradable and sim.buy("RTM", 1).reason
    go(sim, 298)
    assert sim.buy("RTM50C", 1).ok
    go(sim, 299)
    assert sim.buy("RTM50C", 1).reason and sim.buy("RTM", 1).ok


def test_limit_orders_rest_and_fill_at_their_price():
    def dip(run):
        run["rtm"][10] = [4979, 4981, 4980]
    sim = at(2, flat_run(dip))
    assert sim.buy("RTM", 10, limit=50.05).fill_price == 50.01       # marketable: recorded ask
    o, far = sim.buy("RTM", 10, limit=49.90), sim.buy("RTM", 10, limit=40)
    go(sim, 9)
    assert o.status == "OPEN"
    go(sim, 10)
    assert o.status == "TRANSACTED" and o.fill_price == 49.90
    assert sim.cancel(far.id) and not sim.cancel(far.id) and not sim.open_orders


# ---- delta band

def test_default_fine_is_ten_percent_per_tick():
    sim = at(2)
    sim.sell("RTM", 10_000)
    before = sim.nlv
    sim._advance()
    assert sim.fines == pytest.approx(300) and sim.nlv == pytest.approx(before - 300)
    sim.buy("RTM", 3_000)                                   # exactly on the limit: no fine
    sim._advance()
    assert sim.fines == pytest.approx(300)


@pytest.mark.parametrize("rate", [0, 0.1])
def test_band_counts_every_tick_outside_once(rate):
    def drift(run):
        for t in range(297, 300):
            run["delta"][t] = [1.0] * 10
    sim = at(2, flat_run(drift, unusable=[298]), fine_rate=rate)
    for _ in range(6):
        sim.buy("RTM50C", 100)
    sim.target("RTM", -30_000)
    sim.sell("RTM", 10_000), sim.sell("RTM", 10_000)
    go(sim, 100)
    sim.target("RTM", -30_000)
    go(sim, 297)
    before = (sim.breach_ticks, sim.excess)
    assert before == (98, 98 * 13_000)                      # -20,000 from tick 2 to 99
    assert sim.portfolio_delta == 30_000
    finish(sim)
    assert sim.breach_ticks == 98 + 3 and sim.excess == pytest.approx(98 * 13_000 + 3 * 23_000)
    assert sim.fines == pytest.approx(sim.excess * rate)


def test_blank_implied_delta_uses_the_announced_one():
    def blank(run):
        run["delta"] = [[float("nan")] * 10] * 300
        run["delta_announced"] = [[0.8] * 10] * 300
    sim = at(2, flat_run(blank))
    assert sim.options["RTM50C"].delta is None
    sim.buy("RTM50C", 10)
    assert sim.portfolio_delta == pytest.approx(800)


# ---- recordings and order of the runs

def test_all_498_runs(recordings):
    assert len(recordings) == len(set(recordings.ids)) == 498
    parts = [recordings.select(split=s) for s in ("train", "validation", "test")]
    assert sorted(sum(parts, [])) == list(range(498))


def test_random_order_plays_every_run_once_before_repeating():
    a, b, c = Playlist(range(498), 7), Playlist(range(498), 7), Playlist(range(498), 8)
    first, second = [a.next() for _ in range(498)], [a.next() for _ in range(498)]
    assert sorted(first) == sorted(second) == list(range(498))
    assert first != second and first != sorted(first)
    assert first == [b.next() for _ in range(498)] != [c.next() for _ in range(498)]


def test_nothing_from_the_future_is_visible(recordings):
    run, cut = recordings.load(3), 120
    other = json.loads(json.dumps(run))
    for name in ("rtm", "quotes") + GREEKS:
        for t in range(cut + 1, 300):
            other[name][t] = other[name][cut]
    other["news"] = [n for n in run["news"] if n["seen"] <= cut]
    a, b = Sim(run), Sim(other)
    for t in range(cut + 1):
        go(a, t), go(b, t)
        for s in (a, b):
            s.buy("RTM50C", 1), s.sell("RTM", 40, limit=s.rtm.mid + .05 if t else 50)
        assert repr((a.options, a.rtm, a.news, a.nlv, a.portfolio_delta, a.positions)) == \
            repr((b.options, b.rtm, b.news, b.nlv, b.portfolio_delta, b.positions))


@pytest.mark.parametrize("seed", range(4))
def test_pnl_equals_the_sum_of_its_fills(recordings, seed):
    """Random trading on real runs: limits hold and the P&L matches an independent recount."""
    rng = random.Random(seed)
    sim, cash, held = Sim(recordings.load(rng.randrange(498))), 0.0, dict.fromkeys(TICKERS, 0)
    while not sim.done:
        for _ in range(3):
            t = rng.choice(TICKERS)
            sim.order(t, rng.choice(["BUY", "SELL"]), rng.choice([1, 50, 100]) * (100 if t == "RTM" else 1),
                      rng.choice([None, round(sim.quote(t).mid + rng.choice([-.05, .05]), 2) or None]))
            assert abs(sim.positions["RTM"]) <= 50_000 and sim.option_gross <= 2_500 and abs(sim.option_net) <= 1_000
        last = sim._run["rtm"][sim.tick][2] / 100
        cash -= max(0, abs(sim.portfolio_delta) - 7_000) * 0.10     # 10% per tick
        sim._advance()
    for o in sim.orders.values():
        if o.status == "TRANSACTED":
            n = o.quantity if o.action == "BUY" else -o.quantity
            cash -= n * SHARES[o.ticker] * o.fill_price + o.quantity * (.01 if o.ticker == "RTM" else 1)
            held[o.ticker] += n
    for t, n in held.items():
        value = last if t == "RTM" else max((last - int(t[3:5])) * (1 if t[5] == "C" else -1), 0)
        cash += n * SHARES[t] * value
    assert sim.nlv == pytest.approx(cash, abs=1e-4) and sim.history[-1][0] == round(sim.nlv, 2)


# ---- session

def test_strategy_hooks_and_results(recordings, tmp_path):
    calls = []
    strategy = SimpleNamespace(on_start=lambda s: calls.append("start"), on_end=lambda s: calls.append("end"),
                               on_tick=lambda s: calls.append(s.tick))
    out = tmp_path / "r.csv"
    s = Session(recordings, range(498), 1, strategy, runs=3, speed=MAX, out=out)
    results = s.run_all()
    assert calls.count("start") == calls.count("end") == 3 and calls.count(200) >= 2 and 0 not in calls
    assert [r["number"] for r in results] == [1, 2, 3] and len({r["run_id"] for r in results}) == 3
    assert len(out.read_text().splitlines()) == 4


@pytest.fixture
def api(recordings):
    session = Session(recordings, range(498), 5, runs=2)
    base = serve(session, 0)

    def call(method, path, **q):
        r = urllib.request.Request(f"{base}/{path}?{urlencode(q)}", method=method, headers={"X-API-Key": "x"})
        try:
            with urllib.request.urlopen(r) as f:
                return f.status, json.loads(f.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())
    call.session = session
    return call


def test_rit_api(api):
    order = dict(ticker="RTM50C", type="MARKET", action="BUY", quantity=10)
    assert api("GET", "v1/case")[1]["status"] == "STOPPED"
    assert api("POST", "v1/orders", **order)[0] == 400          # not started
    for _ in range(5):
        api("POST", "sim/step")
    case = api("GET", "v1/case")[1]
    assert (case["status"], case["tick"], case["ticks_per_period"]) == ("ACTIVE", 5, 300)
    secs = {s["ticker"]: s for s in api("GET", "v1/securities")[1]}
    assert set(secs) == set(TICKERS)
    code, o = api("POST", "v1/orders", **order)
    assert code == 200 and o["status"] == "TRANSACTED" and o["vwap"] == secs["RTM50C"]["ask"]
    assert api("GET", "v1/securities", ticker="RTM50C")[1][0]["position"] == 10
    assert api("GET", "v1/trader")[1]["nlv"] == pytest.approx(-20)
    code, o = api("POST", "v1/orders", ticker="RTM", type="LIMIT", action="BUY", quantity=5, price=40)
    assert o["status"] == "OPEN" and [x["order_id"] for x in api("GET", "v1/orders")[1]] == [o["order_id"]]
    assert api("DELETE", f"v1/orders/{o['order_id']}") == (200, {"success": True})
    assert api("GET", "v1/orders")[1] == [] and api("GET", f"v1/orders/{o['order_id']}")[1]["status"] == "CANCELLED"
    api("POST", "v1/orders", ticker="RTM", type="LIMIT", action="BUY", quantity=5, price=40)
    assert len(api("POST", "v1/commands/cancel", all=1)[1]["cancelled_order_ids"]) == 1
    assert api("GET", "v1/limits")[1][1]["gross"] == 10
    assert len(api("GET", "v1/news")[1]) == 1 and api("GET", "v1/news", since=1)[1] == []
    assert api("GET", "v1/securities/book", ticker="RTM")[1]["bids"][0]["price"] == secs["RTM"]["bid"]
    assert api("GET", "v1/securities/history", ticker="RTM", limit=2)[1][0]["tick"] == 5
    for bad in (dict(order, quantity=101), dict(order, quantity="x"), dict(order, action="HOLD"),
                dict(order, type="LIMIT")):
        assert api("POST", "v1/orders", **bad)[0] == 400
    assert api("POST", "v1/orders", **dict(order, ticker="ABC"))[0] == 404
    assert api("GET", "v1/nothing")[0] == 404


def test_stepping_through_two_runs(api):
    ids = []
    while True:
        r = api("POST", "sim/step")[1]
        if r["run_id"] not in ids:
            ids.append(r["run_id"])
        if r["finished"]:
            break
    assert len(ids) == 2 and [r["run_id"] for r in api.session.results] == ids


def test_controls(api):
    s = api.session
    api("POST", "sim/start"), api("POST", "sim/pause")
    assert s.status == "PAUSED" and s.sim.buy("RTM", 1).status == "REJECTED"
    old = s.sim
    api("POST", "sim/restart")
    assert s.sim is not old and s.sim.run_id == old.run_id and s.number == 1
    api("POST", "sim/next")
    assert s.sim.run_id != old.run_id and s.number == 1 and not s.results
    assert api("POST", "sim/speed", value="max")[0] == 200 and s.speed == MAX
    assert api("POST", "sim/speed", value="-1")[0] == 400
    assert api("GET", "sim/state")[1]["status"] == "PAUSED"
