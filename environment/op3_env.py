"""OP3 v1 replay environment (ENVIRONMENT_SPEC v1.1).

    from op3_env import OP3Env, Trade
    env = OP3Env()                       # v1 settings; OP3Env(settings) uses others
    state = env.reset(run_id)
    state, reward, done, info = env.step(Trade("RTM50C", "buy", 10))   # or None = do nothing

Needs: numpy, pandas, pyarrow
"""
import copy
import math
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "clean"

# ---------------------------------------------------------------- settings and case constants

V1_SETTINGS = {
    "delta_band": 7000,                           # shares, applied as +/- after the hedge
    "fine_rate": 0.10,                            # dollars per excess delta share per tick
    "hedge_rule": "to_zero_every_tick",
    "reward_weights": {"a": 0, "b": 0, "c": 0},   # edge, residual delta, limit usage
    "fill_delay_ticks": 0,                        # 0 = fill at the current tick's bid/ask
    "trade_sizes": [1, 5, 10, 25, 50, 100],       # contracts
    "last_option_trade_tick": 298,                # no option trades on tick 299
    "split_percent": {"train": 70, "validation": 15, "test": 15},
}

TICKS = 300
LAST_TICK = TICKS - 1
TICKS_PER_WEEK = 75
OPTIONS = tuple(f"RTM{k}{c}" for k in range(48, 53) for c in "CP")
STRIKES = np.array([int(o[3:5]) for o in OPTIONS], float)
IS_CALL = np.array([o[5] == "C" for o in OPTIONS])
MULTIPLIER = 100
RTM_FEE = 0.01                # dollars per share
OPTION_FEE = 1.00             # dollars per contract
RTM_MAX_TRADE = 10_000        # shares per order
OPTION_MAX_TRADE = 100        # contracts
RTM_LIMIT = 50_000            # shares, gross and net
OPTION_GROSS_LIMIT = 2_500    # contracts
OPTION_NET_LIMIT = 1_000      # contracts

GREEKS = ("delta", "gamma", "vega", "theta")
OPTION_FIELDS = ("bid", "ask", "mid", "implied_vol", "implied_vol_reliable",
                 *GREEKS, *(g + "_announced" for g in GREEKS))
VOL_FIELDS = ("announced_vol", "next_week_vol_low", "next_week_vol_high")
EVALUATION_WINDOWS = (3, 15, 30)    # ticks; 15 is the first evaluation window


class Trade(NamedTuple):
    """One option trade. Size 0 is the same as doing nothing."""
    option: str
    side: str       # "buy" or "sell"
    size: int       # contracts


def check_settings(settings):
    """Stop on anything this version does not support, instead of ignoring it."""
    if set(settings) != set(V1_SETTINGS):
        raise ValueError(f"settings must have exactly these keys: {sorted(V1_SETTINGS)}")
    rate = settings["fine_rate"]
    if not isinstance(rate, (int, float)) or not 0 <= rate < math.inf:
        raise ValueError("fine_rate must be finite and non-negative")
    for key in ("hedge_rule", "fill_delay_ticks", "split_percent"):
        if settings[key] != V1_SETTINGS[key]:
            raise ValueError(f"{key}={settings[key]!r} is not supported yet")
    if not 0 < settings["delta_band"] < math.inf:
        raise ValueError("delta_band must be a positive number of shares")
    sizes = settings["trade_sizes"]
    if not sizes or any(s != int(s) or not 0 < s <= OPTION_MAX_TRADE for s in sizes):
        raise ValueError(f"trade_sizes must be whole numbers from 1 to {OPTION_MAX_TRADE}")
    if settings["last_option_trade_tick"] not in range(LAST_TICK):
        raise ValueError(f"last_option_trade_tick must be from 0 to {LAST_TICK - 1}")
    w = settings["reward_weights"]
    if set(w) != {"a", "b", "c"} or not all(0 <= x < math.inf for x in w.values()):
        raise ValueError("reward_weights must be non-negative a, b and c")
    if w["a"] != 0:
        raise ValueError("reward weight a (edge) is not supported yet")


def split_of(run_id, settings=V1_SETTINGS):
    """'train', 'validation' or 'test'. Fixed by the run_id, so a run never changes group."""
    bucket, p = int(run_id[:8], 16) % 100, settings["split_percent"]
    if bucket < p["train"]:
        return "train"
    return "validation" if bucket < p["train"] + p["validation"] else "test"


# ---------------------------------------------------------------- data

class Run(NamedTuple):
    """One recorded run as arrays: [tick] for ticks, [tick, option] for options."""
    usable: np.ndarray
    ticks: dict
    options: dict


@lru_cache(maxsize=2)
def load_data(data_dir=DATA_DIR):
    """Return {run_id: Run} for every run that is not incomplete. Read once, then kept."""
    data_dir = Path(data_dir)
    runs = pd.read_parquet(data_dir / "runs.parquet", columns=["run_id", "quality"])
    good = set(runs.run_id[runs.quality != "incomplete"])
    tick_fields = ["rtm_bid", "rtm_ask", "rtm_price", "rtm_last", *VOL_FIELDS]
    t = pd.read_parquet(data_dir / "ticks.parquet", columns=["run_id", "tick", "usable", *tick_fields])
    o = pd.read_parquet(data_dir / "options.parquet", columns=["run_id", "tick", "option", *OPTION_FIELDS])
    news = pd.read_parquet(data_dir / "news.parquet",
                           columns=["run_id", "first_seen_tick", "kind", "vol_low"])
    t, o, news = (d[d.run_id.isin(good)] for d in (t, o, news))
    _check_no_look_ahead(t, news)

    o = o.assign(column=o.option.map({name: i for i, name in enumerate(OPTIONS)}))
    options_by_run = dict(tuple(o.groupby("run_id")))
    out = {}
    for run_id, x in t.groupby("run_id"):
        rows = x.tick.to_numpy()
        usable = np.zeros(TICKS, bool)
        usable[rows] = x.usable.to_numpy(bool)
        ticks = {f: _fill((TICKS,), rows, x[f]) for f in tick_fields}
        y = options_by_run[run_id]
        where = (y.tick.to_numpy(), y.column.to_numpy())
        options = {f: _fill((TICKS, len(OPTIONS)), where, y[f]) for f in OPTION_FIELDS}
        options["implied_vol_reliable"] = options["implied_vol_reliable"] == 1
        if np.isnan(options["mid"][usable]).any() or np.isnan(ticks["rtm_price"][usable]).any():
            raise ValueError(f"run {run_id} has a usable tick without prices")
        out[run_id] = Run(usable, ticks, options)
    return out


def _fill(shape, where, values):
    a = np.full(shape, np.nan)
    a[where] = values.to_numpy(float)
    return a


def _check_no_look_ahead(ticks, news):
    """Every announced vol on a usable tick must come from news already seen by that tick."""
    first = (news[news.kind == "current_week"].assign(vol=lambda d: d.vol_low.round(6))
             .groupby(["run_id", "vol"]).first_seen_tick.min())
    t = ticks[ticks.usable & ticks.announced_vol.notna()]
    seen = first.reindex(pd.MultiIndex.from_arrays([t.run_id, t.announced_vol.round(6)])).to_numpy()
    if not (seen <= t.tick.to_numpy()).all():
        raise ValueError("announced_vol is visible before its news")


# ---------------------------------------------------------------- environment

class OP3Env:
    def __init__(self, settings=None, data_dir=DATA_DIR):
        self.settings = copy.deepcopy(V1_SETTINGS if settings is None else settings)
        check_settings(self.settings)
        self.actions = (None,) + tuple(
            Trade(option, side, size)
            for option in OPTIONS for side in ("buy", "sell") for size in self.settings["trade_sizes"]
        )
        self._changes = np.zeros((len(self.actions), len(OPTIONS)), dtype=int)
        for i, trade in enumerate(self.actions[1:], 1):
            self._changes[i, OPTIONS.index(trade.option)] = trade.size if trade.side == "buy" else -trade.size
        self._runs = load_data(data_dir)
        self._done = True

    @property
    def run_ids(self):
        return sorted(self._runs)

    # ---- API

    def reset(self, run_id):
        """Start flat on the first usable tick of a run and return its state."""
        if run_id not in self._runs:
            raise ValueError(f"run {run_id} is unknown or incomplete")
        run = self._runs[run_id]
        if not run.usable.any():
            raise ValueError(f"run {run_id} has no usable tick")
        self._run, self.run_id = run, run_id
        self._tick = self._market = int(run.usable.argmax())    # _market = tick the prices come from
        self._cash, self._rtm = 0.0, 0
        self._pos = np.zeros(len(OPTIONS), int)
        self._done = False
        self._nlv_log = {}
        return self._state()

    def action_masks(self):
        """Legal choices for step(self.actions[i]), using only the current observation."""
        if self._done:
            raise RuntimeError("reset before requesting a mask")
        mask = np.zeros(len(self.actions), dtype=bool)
        mask[0] = True
        if self._run.usable[self._tick] and self._tick <= self.settings["last_option_trade_tick"]:
            mask[1:] = ~np.logical_or.reduce(list(self._violations(self._pos + self._changes[1:]).values()))
        return mask

    def step(self, action=None):
        """Play one tick. Return next_state, reward, done, info."""
        if self._done:
            raise RuntimeError("the episode is over, call reset first")
        tick, usable = self._tick, bool(self._run.usable[self._tick])
        nlv_start = self._nlv_log[tick] = self._nlv()

        fill, orders, reasons = None, [], []
        if not usable:
            status = "skipped_unusable"
        else:
            trade = self._parse(action)
            reasons = self._reject_reasons(trade) if trade else []
            status = "rejected" if reasons else "accepted"
            if trade and not reasons:
                fill = self._fill_option(trade)
            orders = [self._fill_rtm(shares) for shares in self._hedge_orders(self._pos)]

        # the book after the trade and hedge, at this tick's marks
        weights = self.settings["reward_weights"]
        residual_delta, limit_usage = self._delta(), self._limit_usage()
        # One case second per tick. On gaps use the same carried Greeks as the marks.
        excess = max(0.0, abs(residual_delta) - self.settings["delta_band"])
        delta_fine = self.settings["fine_rate"] * excess
        self._cash -= delta_fine
        edge = self._edge()
        risk_penalty = weights["b"] * residual_delta ** 2 + weights["c"] * limit_usage
        option_fees = fill["fee"] if fill else 0.0
        rtm_fees = sum(x["fee"] for x in orders)
        spread_costs = sum(x["spread_cost"] for x in orders) + (fill["spread_cost"] if fill else 0.0)
        info = {
            "tick": tick,
            "usable": usable,
            "status": status,                   # accepted, rejected or skipped_unusable
            "reject_reasons": reasons,
            "action": action,
            "option_fill": fill,
            "hedge_orders": orders,
            "option_fees": option_fees,
            "rtm_fees": rtm_fees,
            "fees": option_fees + rtm_fees,
            "spread_costs": spread_costs,
            "limit_usage": limit_usage,
            **self._account(),
            "outside_delta_band": excess > 0,
            "delta_fine": delta_fine,
            "settlement": None,
        }

        if tick == LAST_TICK:
            info["settlement"] = self._settle()
            self._done = True
        else:
            self._tick += 1
            if self._run.usable[self._tick]:
                self._market = self._tick
        hedged_pnl = self._nlv() - nlv_start
        reward = hedged_pnl + weights["a"] * edge - risk_penalty
        info["reward_parts"] = {"hedged_pnl": hedged_pnl, "edge": edge, "risk_penalty": risk_penalty,
                                "costs": info["fees"] + spread_costs}
        return self._state(), reward, self._done, info

    def evaluation_log(self):
        """Outcome of each tick t: NLV at the start of tick t+3, t+15 and t+30 minus NLV at the start of t.

        Whole book, blank when the later tick does not exist. It looks ahead, so it is only
        available after the episode and must never reach the policy.
        """
        if not self._done or not hasattr(self, "_nlv_log"):
            raise RuntimeError("the evaluation log exists only after the episode is done")
        nlv = pd.Series(self._nlv_log)
        log = pd.DataFrame({"run_id": self.run_id, "tick": nlv.index})
        for n in EVALUATION_WINDOWS:
            log[f"pnl_{n}_ticks"] = nlv.reindex(nlv.index + n).to_numpy() - nlv.to_numpy()
        log["pnl_to_settlement"] = self._cash - nlv.to_numpy()
        return log

    # ---- action

    @staticmethod
    def _parse(action):
        """Return a Trade, or None for do nothing. A malformed action is a bug, so it raises."""
        if action is None:
            return None
        trade = Trade(*action)
        if trade.option not in OPTIONS or trade.side not in ("buy", "sell"):
            raise ValueError(f"not an OP3 action: {action!r}")
        return trade if trade.size != 0 else None

    def _reject_reasons(self, trade):
        if trade.size not in self.settings["trade_sizes"]:
            return ["size_not_allowed"]
        after = self._pos + self._changes[self.actions.index(trade)]
        violations = self._violations(after)
        if self._tick > self.settings["last_option_trade_tick"]:
            violations["too_late_for_option_trade"] = True
        return [reason for reason, failed in violations.items() if failed]

    def _violations(self, after):
        """Same limits for a single order or a batch of candidate positions."""
        delta = self._greek("delta")

        def residual(positions):
            # Same nearest whole-share target as _hedge_orders, without building orders.
            exposure = np.sum(positions * delta, axis=-1) * MULTIPLIER
            return np.abs(exposure - np.clip(np.rint(exposure), -RTM_LIMIT, RTM_LIMIT))

        traded = residual(after)
        return {
            "option_gross_limit": np.abs(after).sum(axis=-1) > OPTION_GROSS_LIMIT,
            "option_net_limit": np.abs(after.sum(axis=-1)) > OPTION_NET_LIMIT,
            "delta_band": (traded > self.settings["delta_band"]) & (traded >= residual(self._pos)),
        }

    def _fill_option(self, trade):
        i, size = OPTIONS.index(trade.option), int(trade.size)
        signed = size if trade.side == "buy" else -size
        price = self._opt("ask" if signed > 0 else "bid")[i]
        fee = OPTION_FEE * size
        self._cash -= price * signed * MULTIPLIER + fee
        self._pos[i] += signed
        return {"option": trade.option, "side": trade.side, "size": size, "price": float(price), "fee": fee,
                "spread_cost": float(abs(price - self._opt("mid")[i]) * size * MULTIPLIER)}

    # ---- hedge

    def _hedge_orders(self, positions):
        """Signed RTM orders that bring delta as close to 0 as whole shares and the RTM limit allow.

        An order that would pass the RTM limit is cut down to land exactly on it.
        """
        need = -self._delta(positions, 0)                       # RTM position that gives zero delta
        target = int(np.clip(round(need), -RTM_LIMIT, RTM_LIMIT))
        if abs(target - need) >= abs(self._rtm - need):         # trading would not get closer
            return []
        left, orders = target - self._rtm, []
        while left:
            orders.append(int(np.clip(left, -RTM_MAX_TRADE, RTM_MAX_TRADE)))
            left -= orders[-1]
        return orders

    def _fill_rtm(self, shares):
        price, mid = self._tick_field("rtm_ask" if shares > 0 else "rtm_bid"), self._tick_field("rtm_price")
        fee = RTM_FEE * abs(shares)
        self._cash -= price * shares + fee
        self._rtm += shares
        return {"side": "buy" if shares > 0 else "sell", "size": abs(shares), "price": price, "fee": fee,
                "spread_cost": abs(price - mid) * abs(shares)}

    # ---- marks and risk, always at the last usable tick

    def _opt(self, field):
        return self._run.options[field][self._market]

    def _tick_field(self, field):
        return float(self._run.ticks[field][self._market])

    def _greek(self, name):
        """From implied vol when it is reliable, otherwise from announced vol."""
        return np.where(self._opt("implied_vol_reliable"), self._opt(name), self._opt(name + "_announced"))

    def _delta(self, positions=None, rtm=None):
        positions = self._pos if positions is None else positions
        rtm = self._rtm if rtm is None else rtm
        return float(rtm + positions @ self._greek("delta") * MULTIPLIER)

    def _position_vega(self):
        return self._greek("vega") * MULTIPLIER * self._pos

    def _nlv(self):
        return float(self._cash + self._rtm * self._tick_field("rtm_price")
                     + self._pos @ self._opt("mid") * MULTIPLIER)

    def _edge(self):
        gap = 100 * (self._tick_field("announced_vol") - self._opt("implied_vol"))      # vol points
        return float(np.where(self._opt("implied_vol_reliable"), self._position_vega() * gap, 0.0).sum())

    def _limit_usage(self):
        return float(max(abs(self._rtm) / RTM_LIMIT, np.abs(self._pos).sum() / OPTION_GROSS_LIMIT,
                         abs(self._pos.sum()) / OPTION_NET_LIMIT))

    def _settle(self):
        s = self._tick_field("rtm_last")
        exercise = np.where(IS_CALL, np.maximum(s - STRIKES, 0), np.maximum(STRIKES - s, 0))
        self._cash = float(self._cash + self._pos @ exercise * MULTIPLIER + self._rtm * s)
        self._pos[:], self._rtm = 0, 0
        return {"price": s, "nlv": self._cash}

    # ---- what the policy sees

    def _account(self):
        return {"rtm_position": self._rtm,
                "option_positions": dict(zip(OPTIONS, self._pos.tolist())),
                "cash": self._cash,
                "nlv": self._nlv(),
                "portfolio_delta": self._delta(),
                "portfolio_vega": float(self._position_vega().sum())}

    def _state(self):
        columns = {f: self._opt(f).tolist() for f in OPTION_FIELDS}
        announced = self._tick_field("announced_vol")
        options = {name: {f: columns[f][i] for f in OPTION_FIELDS} for i, name in enumerate(OPTIONS)}
        for x in options.values():
            x["implied_minus_announced"] = x["implied_vol"] - announced     # NaN when not reliable
        return {
            "tick": self._tick,
            "week": self._tick // TICKS_PER_WEEK + 1,
            "ticks_remaining": LAST_TICK - self._tick,
            "usable": bool(self._run.usable[self._tick]),
            "rtm": {"bid": self._tick_field("rtm_bid"), "ask": self._tick_field("rtm_ask"),
                    "mid": self._tick_field("rtm_price"), "last": self._tick_field("rtm_last")},
            "options": options,
            **{f: self._tick_field(f) for f in VOL_FIELDS},
            "account": self._account(),
        }
