"""Gymnasium adapter. The simulator owns fills, limits, settlement and dollar P&L."""
import gymnasium as gym
import numpy as np

from op3_env import OP3Env, OPTIONS, split_of

DOLLARS = 10_000
FEATURE_VERSION = 1


def observation(state):
    """Fixed scales avoid fitting preprocessing on held-out trajectories."""
    a, s = state["account"], state["rtm"]
    low, high = state["next_week_vol_low"], state["next_week_vol_high"]
    known = np.isfinite(low) and np.isfinite(high)
    x = [state["tick"]/299, (state["tick"] % 75)/75, state["usable"],
         (s["mid"]-50)/5, (s["ask"]-s["bid"])*10, state["announced_vol"],
         known, low if known else 0, high if known else 0,
         a["rtm_position"]/50000, a["portfolio_delta"]/10000, a["portfolio_vega"]/10000,
         sum(abs(q) for q in a["option_positions"].values())/2500,
         sum(a["option_positions"].values())/1000]
    for name in OPTIONS:
        o = state["options"][name]
        reliable = o["implied_vol_reliable"]
        suffix = "" if reliable else "_announced"
        x.extend([o["mid"]/5, (o["ask"]-o["bid"])*10, reliable,
                  o["implied_minus_announced"]*10 if reliable else 0,
                  o["delta"+suffix], o["vega"+suffix]*10, o["gamma"+suffix],
                  o["theta"+suffix], a["option_positions"][name]/1000])
    result = np.asarray(x, dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError(f"Invalid features at tick {state['tick']}")
    return result


class TradingEnv(gym.Env):
    def __init__(self, split="train"):
        self.sim = OP3Env()
        self.ids = [r for r in self.sim.run_ids if split_of(r) == split]
        self.pending = []
        self.action_space = gym.spaces.Discrete(len(self.sim.actions))
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (14 + 9*len(OPTIONS),), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.pending.clear()
        run = (options or {}).get("run_id")
        if run is None:
            if not self.pending:
                self.pending = self.np_random.permutation(self.ids).tolist()
            run = self.pending.pop()
        if run not in self.ids:
            raise ValueError("Run outside this split")
        return observation(self.sim.reset(run)), {"run_id": run}

    def action_masks(self):
        return self.sim.action_masks()

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError("Unknown action")
        state, reward, done, info = self.sim.step(self.sim.actions[action])
        return observation(state), reward/DOLLARS, done, False, info
