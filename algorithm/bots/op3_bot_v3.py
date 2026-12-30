"""OP3 volatility bot v3 (RIT REST API).  Setup: pip install requests numpy scipy ; python op3_bot_v3.py [--dry]

Every second it (1) reads the implied vol of each strike, (2) predicts where vol is heading: each strike snaps back
to the common level, and that level drifts to the announced vol during the week, then (3) solves for the most
profitable portfolio that respects the gross, net, RTM and delta limits, and trades to it.
"""
import os, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from math import sqrt

import numpy as np
from scipy.optimize import linprog
from scipy.special import ndtr

URL, KEY = "http://localhost:9999/v1", os.getenv("RIT_API_KEY", "PUT_YOUR_KEY_HERE")
OPTS = [f"RTM{k}{c}" for k in range(48, 53) for c in "CP"]
STRIKE, CALL = np.repeat(np.arange(48, 53), 2).astype(float), np.tile([True, False], 5)
END, WEEK, YEAR = 300, 75, 3600           # ticks per run / week / year
NET, GROSS, RTM_MAX = 1000, 2500, 50_000  # position limits
OPT_CLIP, RTM_CLIP = 100, 10_000          # max order size
FINE = 0.10                               # $ fine per second per delta beyond +-7,000
SPARE_NET = 100                           # room left under the net limit when a swap would otherwise get stuck
MAX_BATCHES = 6                           # ... that is, when it would need more batches of orders than this
BAND = 6000                               # keep delta inside this (the real band is 7,000)
AHEAD = 5                                 # value options at the vol expected this many ticks ahead
EXIT_SHARE = 0.25                         # share of the cost of closing that is charged when opening
LAST_TRADE = 298                          # options stop trading after this tick; positions then settle
SLIP = 0.01                               # $ a limit price may give up if the quote moves while sending

NEWS = re.compile(r"(this|next) week\D*?(\d+(?:\.\d+)?)\s*%?(?:\s*(?:-|–|~|to|and)\s*(\d+(?:\.\d+)?))?\s*%", re.I)
FIRST = re.compile(r"current annualized realized volatility is (\d+(?:\.\d+)?)\s*%", re.I)

# share of the gap between implied and announced vol that is still open at each tick of weeks 2-4 (training runs)
GAP_T = [1, 6, 11, 16, 21, 26, 31, 36, 41, 46, 51, 56, 61, 66, 71, 75]
GAP = [1.11, .84, .65, .51, .43, .375, .31, .25, .2, .15, .093, .06, .035, .025, .015, .01]


def gap_left(t):
    return max(.02, (58 - t) / 58) if t < WEEK else float(np.interp(t % WEEK, GAP_T, GAP))


def bs(S, K, T, v, call):
    """Black-Scholes price, delta and vega (per 1.00 of vol), r = 0."""
    s = v * sqrt(T)
    a = np.log(S / K) / s + s / 2
    c, nd = S * ndtr(a) - K * ndtr(a - s), ndtr(a)
    return np.where(call, c, c - S + K), np.where(call, nd, nd - 1), S * sqrt(T) * np.exp(-a * a / 2) / 2.5066282746


def strike_vols(mid, S, T):
    """Implied vol of each strike (nan when the price says too little about it)."""
    lo, hi = np.full(10, .01), np.full(10, 2.0)
    for _ in range(22):
        m = (lo + hi) / 2
        low = bs(S, STRIKE, T, m, CALL)[0] < mid
        lo, hi = np.where(low, m, lo), np.where(low, hi, m)
    vega = bs(S, STRIKE, T, lo, CALL)[2]
    vega[(lo < .02) | (lo > 1.5) | (vega < .3)] = 0      # .3: half a cent is then under 1.7 vol points
    w = vega.reshape(5, 2)
    tot = w.sum(1)
    return np.where(tot > 0, (lo.reshape(5, 2) * w).sum(1) / np.where(tot > 0, tot, 1), np.nan)


def read_news(items, var):
    """Store the vol of each week (0-3): announced value, or the midpoint of a forecast range."""
    for n in sorted(items, key=lambda n: n["news_id"]):
        text = f"{n.get('headline', '')} {n.get('body', '')}"
        first = FIRST.search(text)
        if first: var[(n["tick"] + 1) // WEEK] = float(first[1]) / 100
        for when, a, b in NEWS.findall(text):
            var[(n["tick"] + 1) // WEEK + (when.lower() == "next")] = (float(a) + float(b or a)) / 200


class Model:
    def __init__(self):
        self.t, self.gap, self.ann = None, None, None

    def update(self, t, S, mid, var):
        """Once per tick: return (vol to value options at, vol of each option to compute deltas with)."""
        T, wk = (END - t) / YEAR, min(t // WEEK, 3)
        known = [w for w in var if w <= wk]
        self.ann = ann = var[max(known)] if known else var[min(var)]
        k = strike_vols(mid, S, T)
        obs = float(np.nanmean(k)) if (~np.isnan(k)).any() else None
        own = np.repeat(np.where(np.isnan(k), ann, k), 2)
        if t % WEEK == 0 and t:                 # the news is out but implied vol only jumps on the next tick
            return obs or ann, own
        new = self.gap is None or self.t // WEEK != t // WEEK
        if obs is None:
            level = ann + (0 if new else self.gap)
        elif new:
            level = obs
        else:                                   # blend the predicted level with the observed one
            trust = .5 if t < WEEK else float(np.interp(t % WEEK, [2, 8, 18, 30], [.95, .93, .8, .55]))
            level = (1 - trust) * (ann + self.gap * gap_left(t) / gap_left(self.t)) + trust * obs
        self.t, self.gap = t, level - ann
        then = min(t + AHEAD, (t // WEEK + 1) * WEEK - 1)
        return max(.03, ann + self.gap * gap_left(then) / gap_left(t)), own


I10, Z = np.eye(10), np.zeros
A_EQ = np.hstack([I10, -I10, -I10, I10, Z((10, 3))])


def best_portfolio(t, S, rs, mid, half, fee, vols, x, rtm, net=NET):
    """Linear program: the trades (options, RTM) with the most expected profit after costs, within every limit."""
    T = (END - t) / YEAR
    value, delta = bs(S, STRIKE, T, vols[0], CALL)[0], bs(S, STRIKE, T, vols[1], CALL)[1]
    edge, cost = (value - mid) * 100, half * 100 + fee                          # $ per contract
    later = cost * (EXIT_SHARE if t < LAST_TRADE - 1 else 1)
    drift = .1 * float(np.sign(50 - S)) * max(0, abs(S - 50) - 2)               # RTM turns back beyond 48 / 52
    # variables: options bought, sold, long after, short after, RTM bought, sold, delta beyond the band
    c = np.r_[cost, cost, later - edge - drift * 100 * delta, later + edge + drift * 100 * delta,
              rs / 2 + .01 - drift, rs / 2 + .01 + drift, 3 * FINE + 1]
    one, d = np.ones(10), 100 * delta
    A = np.array([np.r_[Z(20), one, one, 0, 0, 0], np.r_[Z(20), one, -one, 0, 0, 0], np.r_[Z(20), -one, one, 0, 0, 0],
                  np.r_[Z(20), d, -d, 1, -1, -1], np.r_[Z(20), -d, d, -1, 1, -1],
                  np.r_[Z(40), 1, -1, 0], np.r_[Z(40), -1, 1, 0]])
    b = [GROSS, net, net, BAND - rtm, BAND + rtm, RTM_MAX - rtm, RTM_MAX + rtm]
    r = linprog(c, A_ub=A, b_ub=b, A_eq=A_EQ, b_eq=-x, method="highs")
    if r.x is None: return Z(10, int), 0, float(rtm + d @ x)
    dx, h = np.round(r.x[:10] - r.x[10:20]).astype(int), int(round(r.x[40] - r.x[41]))
    return dx, h, float(rtm + h + d @ (x + dx))


def waves(x, dx):
    """Split option trades into batches. Orders of one batch can fill in any order without breaking a limit."""
    x, todo, out = x.astype(int).copy(), dx.copy(), []
    while todo.any() and len(out) < 40:
        gross, up, down, batch = int(abs(x).sum()), int(x.sum()), int(x.sum()), []
        for closing in (True, False):
            for i in np.argsort(-abs(todo), kind="stable"):
                while todo[i]:
                    q, s = int(todo[i]), 1 if todo[i] > 0 else -1
                    held = x[i] + sum(b[1] for b in batch if b[0] == i)
                    if (held * s < 0) != closing: break
                    n = min(abs(q), OPT_CLIP, NET - up if s > 0 else NET + down, abs(held) if closing else GROSS - gross)
                    if n <= 0: break
                    batch.append((i, s * n)); todo[i] -= s * n
                    if s > 0: up += n
                    else: down -= n
                    if not closing: gross += n
        if not batch: break
        for i, q in batch: x[i] += q
        out.append(batch)
    return out, not todo.any()


def snapshot(sec):
    """RTM mid and spread, option mids, half spreads, fees, positions. None if a price is missing."""
    r, o = sec["RTM"], [sec[k] for k in OPTS]
    if r["bid"] <= 0 or any(s["ask"] <= 0 for s in o): return None
    bid, ask = np.array([s["bid"] for s in o], float), np.array([s["ask"] for s in o], float)
    return ((r["bid"] + r["ask"]) / 2, r["ask"] - r["bid"], (bid + ask) / 2, (ask - bid) / 2,
            np.array([s.get("trading_fee") or 0 for s in o], float), np.array([s["position"] for s in o], float), int(r["position"]))


def plan(t, sec, snap, vols):
    """Return ([batch of (ticker, signed qty, limit price)], delta after)."""
    S, rs, mid, half, fee, x, rtm = snap
    for net in (NET, NET - SPARE_NET):
        dx, h, delta = best_portfolio(t, S, rs, mid, half, fee, vols, x, rtm, net)
        steps, complete = waves(x, dx)
        if complete and len(steps) <= MAX_BATCHES: break
    px = lambda k, q: max(.01, round(sec[k]["ask"] + SLIP if q > 0 else sec[k]["bid"] - SLIP, 2))
    out = [[(OPTS[i], q, px(OPTS[i], q)) for i, q in b] for b in steps]
    # spread the hedge over the batches, so delta stays in the band even if there is no time to send them all
    d = 100 * bs(S, STRIKE, (END - t) / YEAR, vols[1], CALL)[1]
    now, sent = rtm + d @ x, 0
    if h and not out: out, steps = [[]], [[]]
    for j, (orders, b) in enumerate(zip(out, steps)):
        now += sum(q * d[i] for i, q in b)
        want = h if j == len(out) - 1 else int(min(max(sent, -BAND - now), max(BAND - now, -BAND - now)))
        q, sent = min(max(want, min(sent, h)), max(sent, h)) - sent, min(max(want, min(sent, h)), max(sent, h))
        while q:
            c = max(-RTM_CLIP, min(RTM_CLIP, q)); orders.append(("RTM", c, None)); q -= c
    return out, delta


class Rit:
    def __init__(self):
        import requests
        self.s = requests.Session()
        self.s.headers["X-API-Key"] = KEY
        self.s.mount("http://", requests.adapters.HTTPAdapter(pool_maxsize=16))
        self.pool, self.rejected, self.late = ThreadPoolExecutor(16), 0, 0   # late = ticks too short to send every order

    def get(self, path, **p):
        r = self.s.get(f"{URL}/{path}", params=p, timeout=2)
        if r.status_code == 401: sys.exit("RIT rejected the API key: set RIT_API_KEY")
        r.raise_for_status()
        return r.json()

    def order(self, o):
        k, q, px = o
        p = dict(ticker=k, type="LIMIT" if px else "MARKET", quantity=abs(q), action="BUY" if q > 0 else "SELL")
        if px: p["price"] = px
        for _ in range(4):
            r = self.s.post(f"{URL}/orders", params=p, timeout=2)
            if r.status_code != 429: break
            time.sleep(float(r.headers.get("Retry-After") or .02))
        if r.ok: return r.json().get("status") == "TRANSACTED"
        self.rejected += 1
        return True                                     # nothing is resting

    def send(self, batches, deadline):
        """Stop at the deadline: the rest would trade on old prices. True if no order was left resting."""
        clean, took = True, 0
        for b in batches:
            start = time.time()
            if start + took > deadline: self.late += 1; break
            clean &= all(list(self.pool.map(self.order, b)))
            took = time.time() - start
        return clean

    def cancel(self): self.s.post(f"{URL}/commands/cancel", params={"all": 1}, timeout=2)


def run(api, dry=False):
    var, last, model, done, vols, tries, shown = {}, 0, Model(), None, None, 0, -99
    seen, length = 0, 1.0                               # when this tick was first seen, and seconds per tick
    while True:
        try:
            case = api.get("case")
            t = case["tick"]
            if case["status"] != "ACTIVE" or t >= END or (done is not None and t < done):
                var, last, model, done, shown = {}, 0, Model(), None, -99
                time.sleep(.02); continue
            now = time.time()
            if t == done and (tries <= 0 or now > seen + .6 * length): time.sleep(.002); continue
            if t != done:
                if done is not None: length = min(1.0, (now - seen) / (t - done))
                seen = now
            secs, news = api.pool.map(lambda a: api.get(a[0], **a[1]), [("securities", {}), ("news", {"since": last})])
            if news:
                read_news([n for n in news if n.get("period", case.get("period")) == case.get("period")], var)
                last = max(n["news_id"] for n in news)
            sec = {s["ticker"]: s for s in secs}
            snap = snapshot(sec)
            if not var or snap is None or t > LAST_TRADE: time.sleep(.01); continue
            if t != done:
                done, tries, vols = t, 3, model.update(t, snap[0], snap[2], var)
            batches, delta = plan(t, sec, snap, vols)
            tries -= 1
            if not batches: tries = 0
            elif not dry and not api.send(batches, seen + .9 * length):     # some limit orders did not fill at once
                time.sleep(.05); api.cancel()
            if t - shown >= 10:
                shown, x = t, snap[5]
                print(f"t={t:3d} RTM={snap[0]:6.2f} announced={model.ann:5.1%} implied={vols[1].mean():5.1%} net={x.sum():6.0f} gross={abs(x).sum():5.0f} "
                      f"delta->{delta:6.0f} orders={sum(map(len, batches)):2d} rejected={api.rejected} late={api.late} NLV={api.get('trader')['nlv']:,.0f}")
        except (OSError, KeyError) as e:                # connection hiccup: requests' errors are OSErrors
            print("retry:", repr(e)[:150]); time.sleep(.1)


if __name__ == "__main__":
    run(Rit(), dry="--dry" in sys.argv)
