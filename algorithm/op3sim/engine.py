"""One recorded run with a trading account on top of it: prices, orders, limits, P&L and delta.

Nothing here generates prices. Every quote is what was recorded, and orders never move it.
"""
import itertools
import json
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

DATA_FILE = Path(__file__).resolve().parent / "data" / "runs.npz"
TICKS, TICKS_PER_WEEK = 300, 75
OPTIONS = [f"RTM{k}{c}" for k in range(48, 53) for c in "CP"]
TICKERS = ["RTM"] + OPTIONS
GREEKS = ("implied_vol", "delta", "gamma", "vega", "theta",
          "delta_announced", "gamma_announced", "vega_announced", "theta_announced")

RTM_LIMIT = 50_000                                  # shares, long or short
OPTION_GROSS_LIMIT, OPTION_NET_LIMIT = 2_500, 1_000  # contracts
MAX_ORDER = {"RTM": 10_000, **{o: 100 for o in OPTIONS}}
FEE_CENTS = {"RTM": 1, **{o: 100 for o in OPTIONS}}  # per share, per contract
SHARES = {"RTM": 1, **{o: 100 for o in OPTIONS}}
DELTA_BAND, FINE_RATE = 7_000, 0.10     # shares; dollars per tick (one second) for each share of delta outside
LAST_OPTION_TICK = 298      # the price that settles the options is already visible at tick 299


@dataclass(frozen=True)
class Quote:
    bid: float
    ask: float
    mid: float


@dataclass(frozen=True)
class Option:
    """Greeks are per share (a contract is 100 shares). None = blank in the recordings."""
    ticker: str
    strike: int
    kind: str                       # "C" or "P"
    bid: float
    ask: float
    mid: float
    implied_vol: Optional[float]
    delta: Optional[float]
    gamma: Optional[float]
    vega: Optional[float]           # per 1 vol point
    theta: Optional[float]          # per trading day
    delta_announced: Optional[float]
    gamma_announced: Optional[float]
    vega_announced: Optional[float]
    theta_announced: Optional[float]


@dataclass
class Order:
    id: int
    tick: int
    ticker: str
    type: str                       # MARKET or LIMIT
    action: str                     # BUY or SELL
    quantity: int
    price: Optional[float]          # limit price
    status: str = "OPEN"            # OPEN, TRANSACTED, CANCELLED or REJECTED
    filled: int = 0
    fill_price: Optional[float] = None
    reason: str = ""

    @property
    def ok(self):
        return self.status in ("OPEN", "TRANSACTED")


class Recordings:
    """Every recorded run, in memory."""

    def __init__(self, path=DATA_FILE):
        if not Path(path).exists():
            raise SystemExit(f"Recordings not found: {path}\nCreate it with: python -m op3sim.pack data/clean")
        with np.load(path) as z:
            data = {name: z[name] for name in z.files}
        self.ids = data["run_ids"].tolist()
        self.quality = data["quality"].tolist()
        self._news = json.loads(str(data["news"]))
        self._data = data

    def __len__(self):
        return len(self.ids)

    def select(self, split="all", quality="all", run=None):
        """Indexes of the runs to play. The split is the one used by tests/test_op3_env.py."""
        if run:
            found = [i for i, x in enumerate(self.ids) if x.startswith(run.lower())]
            if len(found) != 1:
                raise SystemExit(f"{len(found)} recorded runs start with {run!r}, expected exactly one.")
            return found
        return [i for i, x in enumerate(self.ids)
                if split in ("all", split_of(x)) and quality in ("all", self.quality[i])]

    def load(self, i):
        d = self._data
        run = {name: d[name][i].tolist() for name in ("usable", "rtm", "quotes") + GREEKS}
        return {**run, "id": self.ids[i], "quality": self.quality[i], "news": self._news[i]}


def split_of(run_id):
    bucket = int(run_id[:8], 16) % 100
    return "train" if bucket < 70 else "validation" if bucket < 85 else "test"


_order_ids = itertools.count(1)


class Sim:
    """What a strategy trades against: the visible market, the account and the orders of one run."""

    def __init__(self, run, delta_band=DELTA_BAND, fine_rate=FINE_RATE, delta_from="implied"):
        self._run = run
        self.lock = threading.RLock()
        self.run_id, self.quality = run["id"], run["quality"]
        self.delta_band, self.fine_rate, self.delta_from = delta_band, fine_rate, delta_from
        self.tick, self.done, self.halted = 0, False, False
        self.positions = dict.fromkeys(TICKERS, 0)
        self._cash, self._fees = 0, 0                     # whole cents, so nothing is lost to rounding
        self.fines, self.excess, self.breach_ticks, self.max_delta = 0.0, 0.0, 0, 0.0
        self.vwap, self.realized = dict.fromkeys(TICKERS, 0.0), dict.fromkeys(TICKERS, 0.0)
        self.volume = 0                                   # shares and contracts traded, for the statistics
        self.orders, self.log = {}, deque(maxlen=200)
        self.settlement = None
        self.history = []                                 # one row per tick: nlv, delta, RTM, gross, net
        self._options_at = (-1, {})
        self._mark()

    # ---- market

    @property
    def tradable(self):
        """False before the first price and on the few ticks the recorder lost."""
        return self._run["usable"][self.tick] and not self.done and not self.halted

    @property
    def week(self):
        return self.tick // TICKS_PER_WEEK + 1

    def _cents(self, ticker):
        t = self._run["rtm"][self.tick] if ticker == "RTM" else self._run["quotes"][self.tick][_COLUMN[ticker]]
        return t                                          # bid, ask, last

    def quote(self, ticker):
        bid, ask, _ = self._cents(_known(ticker))
        return Quote(bid / 100, ask / 100, (bid + ask) / 200)

    @property
    def rtm(self):
        return self.quote("RTM")

    @property
    def options(self):
        """{ticker: Option} at this tick."""
        if self._options_at[0] != self.tick:
            r, t, out = self._run, self.tick, {}
            for i, name in enumerate(OPTIONS):
                q = self.quote(name)
                greeks = [_blank(r[g][t][i]) for g in GREEKS]
                out[name] = Option(name, int(name[3:5]), name[5], q.bid, q.ask, q.mid, *greeks)
            self._options_at = (t, out)
        return self._options_at[1]

    @property
    def news(self):
        """News visible at this tick, oldest first."""
        return [n for n in self._run["news"] if n["seen"] <= self.tick]

    @property
    def announced_vol(self):
        """This week's announced volatility (0.17 = 17%), or None before the first news."""
        return next((n["low"] for n in reversed(self.news) if n["kind"] == "current_week"), None)

    @property
    def next_week_vol(self):
        """(low, high) forecast for next week, or None when there is none."""
        news = self.news
        if news and news[-1]["kind"] == "next_week_range":
            return news[-1]["low"], news[-1]["high"]
        return None

    # ---- account

    def position(self, ticker):
        return self.positions[_known(ticker)]

    @property
    def cash(self):
        return self._cash / 100 - self.fines

    @property
    def fees(self):
        return self._fees / 100

    @property
    def nlv(self):
        """P&L of the run so far, positions valued at the midpoint. Every run starts at 0."""
        half = 0
        for ticker, n in self.positions.items():
            if n:
                bid, ask, _ = self._cents(ticker)
                half += n * SHARES[ticker] * (bid + ask)
        return self._cash / 100 + half / 200 - self.fines

    def option_delta(self, ticker):
        """Delta per share that counts toward the band."""
        i = _COLUMN[ticker]
        announced = _blank(self._run["delta_announced"][self.tick][i])
        implied = _blank(self._run["delta"][self.tick][i])
        first, second = (implied, announced) if self.delta_from == "implied" else (announced, implied)
        return first if first is not None else second or 0.0

    @property
    def portfolio_delta(self):
        """In RTM shares: RTM position plus 100 x delta for each option contract."""
        return self.positions["RTM"] + sum(
            n * 100 * self.option_delta(t) for t, n in self.positions.items() if n and t != "RTM")

    @property
    def option_gross(self):
        return sum(abs(self.positions[o]) for o in OPTIONS)

    @property
    def option_net(self):
        return sum(self.positions[o] for o in OPTIONS)

    # ---- orders

    def buy(self, ticker, quantity, limit=None):
        return self.order(ticker, "BUY", quantity, limit)

    def sell(self, ticker, quantity, limit=None):
        return self.order(ticker, "SELL", quantity, limit)

    def target(self, ticker, position):
        """Market orders that bring a position to the given size, split to respect the order size limit."""
        orders, gap = [], int(round(position)) - self.position(ticker)
        while gap:
            size = min(abs(gap), MAX_ORDER[ticker])
            orders.append(self.order(ticker, "BUY" if gap > 0 else "SELL", size))
            if orders[-1].status != "TRANSACTED":
                break
            gap -= size if gap > 0 else -size
        return orders

    def order(self, ticker, action, quantity, limit=None):
        """Send an order. Market orders fill at once at the recorded bid or ask."""
        with self.lock:
            _known(ticker)
            action = str(action).upper()
            if action not in ("BUY", "SELL"):
                raise ValueError(f"action must be BUY or SELL, not {action!r}")
            price = None if limit is None else round(float(limit), 2)
            o = Order(next(_order_ids), self.tick, ticker, "MARKET" if limit is None else "LIMIT",
                      action, quantity, price)
            o.reason = self._refusal(o)
            if o.reason:
                o.status = "REJECTED"
                self._note(o)
                return o
            o.quantity = int(quantity)
            self.orders[o.id] = o
            bid, ask, _ = self._cents(ticker)
            at = ask if action == "BUY" else bid
            if price is None or (at <= round(price * 100) if action == "BUY" else at >= round(price * 100)):
                self._fill(o, at)
            else:
                self._note(o)
            return o

    def cancel(self, order_id):
        with self.lock:
            o = self.orders.get(order_id)
            if not o or o.status != "OPEN":
                return False
            o.status = "CANCELLED"
            self._note(o)
            return True

    def cancel_all(self, ticker=None):
        with self.lock:
            ids = [o.id for o in self.open_orders if ticker in (None, o.ticker)]
            return [i for i in ids if self.cancel(i)]

    @property
    def open_orders(self):
        return [o for o in list(self.orders.values()) if o.status == "OPEN"]

    def _refusal(self, o):
        if self.done:
            return "the run is over"
        if self.halted:
            return "the simulator is not running"
        if not self._run["usable"][self.tick]:
            return "no recorded price at this tick"
        if o.ticker != "RTM" and self.tick > LAST_OPTION_TICK:
            return f"options stop trading after tick {LAST_OPTION_TICK}"
        if isinstance(o.quantity, bool) or o.quantity != o.quantity or o.quantity <= 0 or o.quantity % 1:
            return "quantity must be a positive whole number"
        if o.quantity > MAX_ORDER[o.ticker]:
            return f"maximum order size is {MAX_ORDER[o.ticker]:,}"
        if o.price is not None and not o.price > 0:
            return "limit price must be positive"
        return self._over_limit(o)

    def _over_limit(self, o):
        """Name of the limit this order would break. Orders that reduce the overshoot always pass."""
        old = self.positions[o.ticker]
        new = old + (o.quantity if o.action == "BUY" else -o.quantity)
        if o.ticker == "RTM":
            return f"RTM limit is {RTM_LIMIT:,} shares" if abs(new) > max(RTM_LIMIT, abs(old)) else ""
        gross, net = self.option_gross, self.option_net
        if gross - abs(old) + abs(new) > max(OPTION_GROSS_LIMIT, gross):
            return f"option gross limit is {OPTION_GROSS_LIMIT:,} contracts"
        if abs(net - old + new) > max(OPTION_NET_LIMIT, abs(net)):
            return f"option net limit is {OPTION_NET_LIMIT:,} contracts"
        return ""

    def _fill(self, o, cents):
        t, n, size = o.ticker, int(o.quantity), SHARES[o.ticker]
        signed = n if o.action == "BUY" else -n
        old, price = self.positions[t], cents / 100
        self._cash -= signed * size * cents + n * FEE_CENTS[t]
        self._fees += n * FEE_CENTS[t]
        self.volume += n
        new = old + signed
        if old * signed >= 0:                             # opening or adding
            self.vwap[t] = (self.vwap[t] * abs(old) + price * n) / abs(new)
        else:
            closed = min(n, abs(old))
            self.realized[t] += (price - self.vwap[t]) * closed * size * (1 if old > 0 else -1)
            if old * new < 0:
                self.vwap[t] = price
            elif new == 0:
                self.vwap[t] = 0.0
        self.positions[t] = new
        o.status, o.filled, o.fill_price = "TRANSACTED", n, price
        self._note(o)
        self._mark()

    def _note(self, o):
        self.log.append({"tick": self.tick, "id": o.id, "status": o.status, "action": o.action, "ticker": o.ticker,
                         "quantity": o.quantity if isinstance(o.quantity, (int, float)) else str(o.quantity),
                         "price": o.fill_price if o.fill_price is not None else o.price, "reason": o.reason})

    # ---- clock, used by the session and not by strategies

    def _mark(self):
        row = (round(self.nlv, 2), round(self.portfolio_delta, 1), self.positions["RTM"],
               self.option_gross, self.option_net)
        del self.history[self.tick:]
        self.history.append(row)

    def _advance(self):
        """Finish this tick and show the next one. After tick 299 the run settles."""
        with self.lock:
            if self.done:
                raise RuntimeError("the run is over")
            delta = abs(self.portfolio_delta)
            self.max_delta = max(self.max_delta, delta)
            over = max(0.0, delta - self.delta_band)
            if over:
                self.breach_ticks += 1
                self.excess += over
                self.fines += over * self.fine_rate
            self._mark()
            if self.tick == TICKS - 1:
                return self._settle()
            self.tick += 1
            if self.tick > LAST_OPTION_TICK:
                for o in self.open_orders:
                    if o.ticker != "RTM":
                        self.cancel(o.id)
            if self._run["usable"][self.tick]:
                for o in self.open_orders:
                    self._match(o)
            self._mark()

    def _match(self, o):
        """A resting order fills at its own limit price once the recorded quote reaches it."""
        bid, ask, _ = self._cents(o.ticker)
        limit = round(o.price * 100)
        if ask <= limit if o.action == "BUY" else bid >= limit:
            o.reason = self._over_limit(o)
            if o.reason:
                self.cancel(o.id)
            else:
                self._fill(o, limit)

    def _settle(self):
        """Options pay their intrinsic value and RTM closes, both at the last RTM price, without fees."""
        self.cancel_all()
        last = self._run["rtm"][self.tick][2]
        for t, n in self.positions.items():
            if not n:
                continue
            value = last
            if t != "RTM":
                gap = last - int(t[3:5]) * 100
                value = max(gap if t[5] == "C" else -gap, 0)
            self._cash += n * SHARES[t] * value
            self.realized[t] += (value / 100 - self.vwap[t]) * n * SHARES[t]
            self.positions[t], self.vwap[t] = 0, 0.0
        self.settlement, self.done = last / 100, True
        self.history.append((round(self.nlv, 2), 0.0, 0, 0, 0))

    def result(self):
        return {"run_id": self.run_id, "quality": self.quality, "pnl": round(self.nlv, 2),
                "fees": round(self.fees, 2), "fines": round(self.fines, 2), "ticks_outside_band": self.breach_ticks,
                "delta_over_band": round(self.excess, 1), "max_delta": round(self.max_delta, 1),
                "traded": self.volume, "low": min(h[0] for h in self.history), "settlement": self.settlement}


_COLUMN = {o: i for i, o in enumerate(OPTIONS)}


def _known(ticker):
    if ticker not in SHARES:
        raise ValueError(f"unknown ticker {ticker!r}, expected one of {', '.join(TICKERS)}")
    return ticker


def _blank(x):
    return None if x != x else x
