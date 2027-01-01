"""OP3 volatility bot v4 (RIT REST API).  Setup: pip install requests numpy scipy ; python op3_bot_v4.py [--dry]

Every second it (1) reads the implied vol of each strike, (2) predicts the implied vol of each strike over the next
ticks with the formula the market follows, then (3) solves for the most profitable portfolio that respects the gross,
net, RTM and delta limits, and trades to it. Only step 2 and the value given to a position differ from v3.

The formula, found in the training runs. In a week with announced vol `new`, after a week with `old`, at tick t of it:
    implied vol = new + fade x [blend x (1 + shock + jitter + bump) - new]
    fade    1 - t / end, then 0. `end` is random, 33 to 76, and is the only thing that takes time to learn
    blend   goes in a straight line from old to new during the first 15 ticks
    shock   +30% or -30%, visible from the first tick of the week
    jitter  uniform within +-10%, new for each strike at each tick
    bump    now and then one strike starts at +-15%, which fades to 0 in 10 ticks; none in the first 16 ticks of a run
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
HOLD = 0.4                                # value options as if each tick this share of the position is kept
EXIT_SHARE = 0.20                         # share of the cost of closing that is charged when opening
LAST_TRADE = 298                          # options stop trading after this tick; positions then settle
SLIP = 0.01                               # $ a limit price may give up if the quote moves while sending

NEWS = re.compile(r"(this|next) week\D*?(\d+(?:\.\d+)?)\s*%?(?:\s*(?:-|–|~|to|and)\s*(\d+(?:\.\d+)?))?\s*%", re.I)
FIRST = re.compile(r"current annualized realized volatility is (\d+(?:\.\d+)?)\s*%", re.I)

SHOCK, JITTER = 0.30, 0.10                # the formula above
BUMP, BUMP_LEN, BUMP_RATE = 0.15, 10, 0.015
NOISE = 0.0135                            # small extra noise of implied vol, as a share of it
AHEAD = 8                                 # ticks predicted
REALIZED = 0.97                           # realized vol / announced vol

ENDS = np.arange(33, 77, 1.5)             # possible values of `end`; later ones are more likely
FADE = np.maximum(0, 1 - np.arange(WEEK) / ENDS[:, None])
# states of a strike: no bump, or a bump up (then down) of age 0-9. NEXT holds the chances of moving between them
SIZE = BUMP * (1 - np.arange(BUMP_LEN) / BUMP_LEN)
SIZE = np.r_[0, SIZE, -SIZE]
NEXT = np.zeros((len(SIZE), len(SIZE)))
for i in range(len(SIZE)):
    if i % BUMP_LEN: NEXT[i, i + 1] = 1   # one tick older
    else: NEXT[i, [0, 1, 1 + BUMP_LEN]] = 1 - BUMP_RATE, BUMP_RATE / 2, BUMP_RATE / 2
SIZE_AHEAD = np.array([np.linalg.matrix_power(NEXT, h) @ SIZE for h in range(AHEAD + 1)]).T
KEEP = (1 - HOLD) * HOLD ** np.arange(AHEAD)
KEEP[-1] = HOLD ** (AHEAD - 1)            # weight of the value 1, 2, ... ticks ahead


def bs(S, K, T, v, call):
    """Black-Scholes price, delta and vega (per 1.00 of vol), r = 0."""
    s = v * sqrt(T)
    a = np.log(S / K) / s + s / 2
    c, nd = S * ndtr(a) - K * ndtr(a - s), ndtr(a)
    return np.where(call, c, c - S + K), np.where(call, nd, nd - 1), S * sqrt(T) * np.exp(-a * a / 2) / 2.5066282746


def strike_vols(mid, S, T):
    """Implied vol and vega of each strike (nan when the price says too little about it)."""
    lo, hi = np.full(10, .01), np.full(10, 2.0)
    for _ in range(22):
        m = (lo + hi) / 2
        low = bs(S, STRIKE, T, m, CALL)[0] < mid
        lo, hi = np.where(low, m, lo), np.where(low, hi, m)
    vega = bs(S, STRIKE, T, lo, CALL)[2]
    vega[(lo < .02) | (lo > 1.5) | (vega < .3)] = 0      # .3: half a cent is then under 1.7 vol points
    w = vega.reshape(5, 2)
    tot = w.sum(1)
    return np.where(tot > 0, (lo.reshape(5, 2) * w).sum(1) / np.where(tot > 0, tot, 1), np.nan), tot / 2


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
        self.ann, self.key, self.seen = None, None, {}           # seen: {tick: (implied vols, vegas)} of this week

    def start(self, wk, old, new):
        """Before the first price of a week: every end is possible, and bumps may be left from last week."""
        t = np.arange(WEEK)
        self.old, self.new, self.wk = old, new, wk
        self.blend = old + (new - old) * np.minimum(1, t / 15)
        self.shock, self.log, self.done = None, np.log(ENDS - 31), 0
        self.p = np.zeros((len(ENDS), 5, len(SIZE)))
        self.p[:] = np.linalg.matrix_power(NEXT, 60)[0] if wk else np.eye(len(SIZE))[0]

    def learn(self, t, k, vega):
        """Bayes' rule: how well does each (end, bump) explain the implied vols k at tick t of the week?"""
        for u in range(self.done + 1, t + 1):
            if self.wk or u >= 16: self.p = self.p @ NEXT
        self.done, ok = t, (~np.isnan(k)) & (vega > .8)
        if not ok.any(): return
        if self.shock is None: self.shock = SHOCK if k[ok].mean() >= self.blend[t] else -SHOCK
        size = np.maximum(FADE[:, t] * self.blend[t], 1e-5)[:, None, None]
        mid = self.new + FADE[:, t] * (self.blend[t] * (1 + self.shock) - self.new)
        sd = np.sqrt((NOISE * mid[:, None]) ** 2 + (.004 / vega[ok]) ** 2)[..., None]
        x, half = (k[ok][:, None] - mid[:, None, None] - size * SIZE) / sd, JITTER * size / sd
        like = (ndtr(x + half) - ndtr(x - half)) / (2 * half * sd) + .02         # .02: never rule anything out
        self.p[:, ok] *= like
        tot = self.p.sum(-1)
        self.p /= tot[..., None]
        self.log += np.log(tot).sum(1)
        self.log -= self.log.max()

    def predict(self, t):
        """Expected implied vol of each strike 0, 1, ... ticks ahead (rows). A forecast stops at the end of the week."""
        u, w = np.minimum(t + np.arange(AHEAD + 1), WEEK - 1), np.exp(self.log)
        v = self.new + FADE[:, None, u] * (self.blend[u] * (1 + (self.shock or 0) + self.p @ SIZE_AHEAD) - self.new)
        return np.einsum("e,ekh->hk", w / w.sum(), v)

    def update(self, t, S, mid, var):
        """Once per tick: return (value of each option, vol of each option to compute deltas with)."""
        wk, u = min(t // WEEK, 3), t % WEEK
        known = [w for w in var if w <= wk]
        self.ann = new = var[max(known)] if known else var[min(var)]
        before = [w for w in var if w < wk]
        old = var[max(before)] if before else new
        T = END - t
        k, vega = strike_vols(mid, S, T / YEAR)
        own = np.repeat(np.where(np.isnan(k), new, k), 2)
        if wk and u == 0:                       # the news is out but implied vol only jumps on the next tick
            ahead, fade = 3, 1 - 3 / 62
            blend = old + (new - old) * ahead / 15
            v = np.array([new + fade * (blend * (1 + s) - new) for s in (SHOCK, -SHOCK)])     # both are as likely
            v = np.sqrt((v ** 2 * (T - ahead) + (REALIZED * new) ** 2 * ahead) / T)[:, None]
            jump = bs(S, STRIKE, T / YEAR, np.maximum(v, .03), CALL)[0].mean(0)
            return .6 * jump + .4 * bs(S, STRIKE, T / YEAR, own, CALL)[0], own
        if self.key != (wk, old, new):          # new week, or its news came late: learn again from its prices
            self.seen = {a: b for a, b in self.seen.items() if a // WEEK == wk}
            self.key = wk, old, new
            self.start(*self.key)
            for a in sorted(self.seen): self.learn(a % WEEK, *self.seen[a])
        self.seen[t] = k, vega
        self.learn(u, k, vega)
        iv, h = self.predict(u)[1:], np.minimum(np.arange(1, AHEAD + 1), WEEK - 1 - u)[:, None]
        # price at today's RTM price: until then the option earns the realized vol, after that the predicted implied vol
        v = np.sqrt((np.maximum(iv, .02) ** 2 * (T - h) + (REALIZED * new) ** 2 * h) / T)
        return KEEP @ bs(S, STRIKE, T / YEAR, np.repeat(np.maximum(v, .03), 2, 1), CALL)[0], own


I10, Z = np.eye(10), np.zeros
A_EQ = np.hstack([I10, -I10, -I10, I10, Z((10, 3))])


def best_portfolio(t, S, rs, mid, half, fee, view, x, rtm, net=NET):
    """Linear program: the trades (options, RTM) with the most expected profit after costs, within every limit."""
    T = (END - t) / YEAR
    value, delta = view[0], bs(S, STRIKE, T, view[1], CALL)[1]
    edge, cost = (value - mid) * 100, half * 100 + fee                          # $ per contract
    later = cost * (EXIT_SHARE if t < LAST_TRADE - 1 else 0)                   # settlement is free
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


def plan(t, sec, snap, view):
    """Return ([batch of (ticker, signed qty, limit price)], delta after)."""
    S, rs, mid, half, fee, x, rtm = snap
    for net in (NET, NET - SPARE_NET):
        dx, h, delta = best_portfolio(t, S, rs, mid, half, fee, view, x, rtm, net)
        steps, complete = waves(x, dx)
        if complete and len(steps) <= MAX_BATCHES: break
    px = lambda k, q: max(.01, round(sec[k]["ask"] + SLIP if q > 0 else sec[k]["bid"] - SLIP, 2))
    out = [[(OPTS[i], q, px(OPTS[i], q)) for i, q in b] for b in steps]
    # spread the hedge over the batches, so delta stays in the band even if there is no time to send them all
    d = 100 * bs(S, STRIKE, (END - t) / YEAR, view[1], CALL)[1]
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
    var, last, model, done, view, tries, shown = {}, 0, Model(), None, None, 0, -99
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
                done, tries, view = t, 3, model.update(t, snap[0], snap[2], var)
            batches, delta = plan(t, sec, snap, view)
            tries -= 1
            if not batches: tries = 0
            elif not dry and not api.send(batches, seen + .9 * length):     # some limit orders did not fill at once
                time.sleep(.05); api.cancel()
            if t - shown >= 10:
                shown, x = t, snap[5]
                print(f"t={t:3d} RTM={snap[0]:6.2f} announced={model.ann:5.1%} implied={view[1].mean():5.1%} net={x.sum():6.0f} gross={abs(x).sum():5.0f} "
                      f"delta->{delta:6.0f} orders={sum(map(len, batches)):2d} rejected={api.rejected} late={api.late} NLV={api.get('trader')['nlv']:,.0f}")
        except (OSError, KeyError) as e:                # connection hiccup: requests' errors are OSErrors
            print("retry:", repr(e)[:150]); time.sleep(.1)


if __name__ == "__main__":
    run(Rit(), dry="--dry" in sys.argv)
