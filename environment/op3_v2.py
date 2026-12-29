"""Opt-in V2 execution. A step is one policy decision, not necessarily a market tick."""
import math
from typing import NamedTuple

import numpy as np

from op3_env import (DATA_DIR, OP3Env, OPTIONS, OPTION_MAX_TRADE, OPTION_GROSS_LIMIT,
                     OPTION_NET_LIMIT, RTM_LIMIT, RTM_MAX_TRADE, Trade, V1_SETTINGS)


def band_order(delta, position, target):
    """Minimum whole shares to reach target after a breach, subject to RTM capacity."""
    if abs(delta) <= 7000:
        return 0
    size = math.ceil(abs(delta)-target)
    return max(-RTM_LIMIT-position, min(RTM_LIMIT-position, -size if delta > 0 else size))


def hedge_orders(sim, positions):
    left = band_order(sim._delta(positions), sim._rtm, sim.band_target)
    orders = []
    while left:
        child = max(-RTM_MAX_TRADE, min(RTM_MAX_TRADE, left))
        orders.append(child)
        left -= child
    return orders


class Close(NamedTuple):
    option: str


class OP3V2(OP3Env):
    def __init__(self, *, option_budget=10, mask_delta=False, fine_rate=0.10,
                 direction_lock=True, band_target=None,
                 sizes=(5, 10, 25, 50, 100, 200, 300, 500, 750, 1000), data_dir=DATA_DIR):
        if type(option_budget) is not int or option_budget < 1:
            raise ValueError("option_budget must be a positive whole number of child orders")
        sizes = tuple(sizes)
        if not sizes or any(type(x) is not int or not 1 <= x <= OPTION_GROSS_LIMIT+OPTION_NET_LIMIT
                            for x in sizes) or len(set(sizes)) != len(sizes):
            raise ValueError("Expected distinct integer quantities from 1 to 3500")
        super().__init__({**V1_SETTINGS, "fine_rate": fine_rate}, data_dir)
        if band_target is not None and not 0 <= band_target <= self.settings["delta_band"]:
            raise ValueError("Hedge target must lie within the delta band")
        self.band_target = band_target
        if band_target is not None:
            self.settings["hedge_rule"] = "band"
        self.settings.update(direction_lock=direction_lock, band_target=band_target,
                             option_budget=option_budget, mask_delta=mask_delta, trade_sizes=list(sizes))
        self.actions = (None,) + tuple(Trade(o, side, n) for o in OPTIONS
                                       for side in ("buy", "sell") for n in sizes) + tuple(map(Close, OPTIONS))
        self._changes = np.zeros((len(self.actions), len(OPTIONS)), dtype=int)
        for i, a in enumerate(self.actions):
            if isinstance(a, Trade):
                self._changes[i, OPTIONS.index(a.option)] = a.size if a.side == "buy" else -a.size
        self._quantities = np.abs(self._changes).sum(axis=1)
        self._size_menu = np.asarray(sizes)

    def _hedge_orders(self, positions):
        if self.band_target is None:
            return super()._hedge_orders(positions)
        return hedge_orders(self, positions)

    def reset(self, run_id):
        self._directions = np.zeros(len(OPTIONS), dtype=int)
        self.remaining = self.settings["option_budget"]
        self._start = None
        return super().reset(run_id)

    def _state(self):
        return dict(super()._state(), orders_remaining=self.remaining)

    def action_masks(self):
        if self._done:
            raise RuntimeError("reset before requesting a mask")
        mask = np.zeros(len(self.actions), dtype=bool)
        mask[0] = True
        if not self._run.usable[self._tick] or self._tick > self.settings["last_option_trade_tick"]:
            return mask
        # Each aggregate moves one position monotonically. Both net and gross
        # absolute exposure are convex, so checking the endpoint covers every child.
        end = self._pos + self._changes
        close = slice(-len(OPTIONS), None)
        np.fill_diagonal(end[close], 0)
        qty = self._quantities.copy()
        qty[close] = np.abs(self._pos)
        mask = qty <= self.remaining * OPTION_MAX_TRADE
        mask[close] &= (qty[close] > 0) & ~np.isin(qty[close], self._size_menu)
        if self.settings["direction_lock"]:
            # Sizes are grouped by option then side. Closing a long is a sale.
            sides = mask[1:-len(OPTIONS)].reshape(len(OPTIONS), 2, -1)
            sides[:, 0, :] &= (self._directions >= 0)[:, None]
            sides[:, 1, :] &= (self._directions <= 0)[:, None]
            mask[close] &= self._directions * self._pos <= 0
        if self.settings["mask_delta"]:
            mask &= ~np.logical_or.reduce(list(self._violations(end).values()))
        else:
            mask &= np.abs(end).sum(axis=1) <= OPTION_GROSS_LIMIT
            mask &= np.abs(end.sum(axis=1)) <= OPTION_NET_LIMIT
        mask[0] = True
        return mask

    def step(self, action=None):
        """Submit one all-or-none request, or finish with None. No silent clipping."""
        i = self.actions.index(action)
        if not self.action_masks()[i]:
            raise ValueError(f"Masked action {action!r}")
        tick = self._tick
        start = self._nlv()
        if self._start is None:
            self._start = start
        fills = []
        request = self.actions[i]
        if isinstance(request, Close):
            pos = int(self._pos[OPTIONS.index(request.option)])
            request = Trade(request.option, "sell" if pos > 0 else "buy", abs(pos))
        if request:
            self._directions[OPTIONS.index(request.option)] = 1 if request.side == "buy" else -1
            left = request.size
            while left:
                child = min(left, OPTION_MAX_TRADE)
                fills.append(self._fill_option(request._replace(size=child)))
                left -= child
                self.remaining -= 1

        fees = sum(f["fee"] for f in fills)
        spread = sum(f["spread_cost"] for f in fills)
        advance = not request or self.remaining == 0
        if advance:
            # Reuse V1's automatic hedge, fine, clock, carried quotes and settlement.
            self.remaining = self.settings["option_budget"]
            self._directions.fill(0)
            state, _, done, info = super().step(None)
            self._nlv_log[tick] = self._start
            self._start = None
        else:
            state, done = self._state(), False
            info = dict(tick=tick, usable=True, status="accepted", reject_reasons=[],
                        hedge_orders=[], rtm_fees=0., fees=0., spread_costs=0.,
                        delta_fine=0., settlement=None, limit_usage=self._limit_usage(),
                        outside_delta_band=abs(self._delta()) > self.settings["delta_band"],
                        reward_parts=dict(costs=0., edge=self._edge(), risk_penalty=0.),
                        **self._account())
        # Attribute execution costs immediately. Decision rewards telescope even
        # if a rollout ends in the middle of a tick.
        reward = self._nlv() - start
        info.update(action=action, option_fills=fills, option_fees=fees, advanced=advance,
                    fees=info["fees"] + fees, spread_costs=info["spread_costs"] + spread)
        info.pop("option_fill", None)
        info["reward_parts"].update(hedged_pnl=reward, costs=info["fees"] + info["spread_costs"])
        return state, reward, done, info
