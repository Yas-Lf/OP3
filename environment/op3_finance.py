"""Forward variance proxy and a deterministic valuation benchmark for OP3."""
import numpy as np
from scipy.special import ndtr

from op3_env import (OPTIONS, STRIKES, IS_CALL, TICKS, TICKS_PER_WEEK, MULTIPLIER,
                     OPTION_FEE, RTM_LIMIT, OPTION_NET_LIMIT, Trade)


def valuation(state):
    """Zero-rate Black-Scholes. Unknown weeks use today's volatility."""
    t = state["tick"]
    left = TICKS - t
    vol = state["announced_vol"]
    low, high = state["next_week_vol_low"], state["next_week_vol_high"]
    forecast = (low + high)/2 if np.isfinite([low, high]).all() else vol
    next_ticks = TICKS_PER_WEEK if left > TICKS_PER_WEEK else 0
    variance = ((left-next_ticks)*vol**2 + next_ticks*forecast**2) / left
    sigma = np.sqrt(variance)
    spot = state["rtm"]["mid"]
    scale = max(sigma*np.sqrt(left/(15*240)), 1e-12)
    d1 = np.log(spot/STRIKES)/scale + scale/2
    calls = spot*ndtr(d1) - STRIKES*ndtr(d1-scale)
    fair = np.where(IS_CALL, calls, calls-spot+STRIKES)
    quotes = [state["options"][o] for o in OPTIONS]
    buy = (fair - np.array([q["ask"] for q in quotes]))*MULTIPLIER - OPTION_FEE
    sell = (np.array([q["bid"] for q in quotes]) - fair)*MULTIPLIER - OPTION_FEE
    return sigma, fair, buy, sell


def financial_features(state):
    sigma, fair, buy, sell = valuation(state)
    a = state["account"]
    pos = np.array([a["option_positions"][o] for o in OPTIONS])
    def exposure(greek):
        return MULTIPLIER * sum(q * o[greek if o["implied_vol_reliable"] else greek+"_announced"]
                                for q, o in zip(pos, (state["options"][k] for k in OPTIONS)))
    # Capacity after a hypothetical hedge to zero, before rounding to whole shares.
    target = np.clip(a["rtm_position"]-a["portfolio_delta"], -RTM_LIMIT, RTM_LIMIT)
    net = pos.sum()
    features = [sigma, exposure("gamma")/100000, exposure("theta")/10000,
                1-target/RTM_LIMIT, 1+target/RTM_LIMIT,
                1-net/OPTION_NET_LIMIT, 1+net/OPTION_NET_LIMIT]
    for i in range(len(OPTIONS)):
        features.extend([state["rtm"]["mid"]/STRIKES[i]-1, fair[i]/5, buy[i]/100, sell[i]/100])
    return np.array(features, dtype=np.float32)


def fair_value_action(sim, state):
    """Largest positive estimated entry edge per contract, then largest legal size."""
    _, _, buy, sell = valuation(state)
    edges = {(o, side): values[i] for i, o in enumerate(OPTIONS)
             for side, values in (("buy", buy), ("sell", sell))}
    mask = sim.action_masks()
    candidates = ((edges[a.option, a.side], a.size, i)
                  for i, a in enumerate(sim.actions) if mask[i] and isinstance(a, Trade))
    edge, _, i = max(candidates, default=(0, 0, 0))
    return i if edge > 0 else 0
