"""Independent switches for execution and valuation inputs on the frozen V1 split."""
import gymnasium as gym
import numpy as np
from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer

from op3_env import OP3Env, split_of
from op3_finance import financial_features
from op3_gym import TradingEnv, observation, DOLLARS
from op3_v2 import OP3V2


class ExperimentEnv(TradingEnv):
    def __init__(self, split="train", *, execution=True, finance=False, **settings):
        self.sim = OP3V2(**settings) if execution else OP3Env()
        if not execution and settings:
            raise ValueError("Execution settings require V2")
        self.ids = [r for r in self.sim.run_ids if split_of(r) == split]
        if not self.ids:
            raise ValueError("Unknown or empty split")
        self.pending = []
        self.execution, self.finance = execution, finance
        self.action_space = gym.spaces.Discrete(len(self.sim.actions))
        width = 104 + int(execution) + 47 * int(finance)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (width,), np.float32)
        self.market_ticks = 0

    def _features(self, state):
        parts = [observation(state)]
        if self.execution:
            parts.append([state["orders_remaining"]/self.sim.settings["option_budget"]])
        if self.finance:
            parts.append(financial_features(state))
        x = np.concatenate(parts).astype(np.float32)
        if not np.isfinite(x).all():
            raise ValueError("Invalid V2 features")
        return x

    def reset(self, *, seed=None, options=None):
        _, info = super().reset(seed=seed, options=options)
        return self._features(self.sim._state()), info

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError("Unknown action")
        state, reward, done, info = self.sim.step(self.sim.actions[action])
        info.setdefault("advanced", True)
        self.market_ticks += int(info["advanced"])
        return self._features(state), reward/DOLLARS, done, False, info


class MarketTimeBuffer(MaskableRolloutBuffer):
    """Use lambda once per market transition with undiscounted terminal P&L."""
    def compute_returns_and_advantage(self, last_values, dones):
        if self.gamma != 1.:
            raise ValueError("MarketTimeBuffer requires undiscounted returns")
        next_values = last_values.detach().cpu().numpy().flatten()
        continuation = 1.0 - dones.astype(np.float32)
        trace = 0.
        # Feature zero is tick / 299 in all four experiment arms.
        clock = self.observations[:, :, 0]
        for i in reversed(range(self.buffer_size)):
            # At rollout boundary there is no further trace. Gamma must be 1
            # since the next observation's clock is unavailable there.
            crossed = True if i == self.buffer_size-1 else clock[i] != clock[i+1]
            decay = np.where(crossed, self.gae_lambda, 1.)
            td = self.rewards[i] + continuation*next_values - self.values[i]
            trace = td + continuation*decay*trace
            self.advantages[i] = trace
            next_values = self.values[i]
            continuation = 1.0 - self.episode_starts[i]
        self.returns = self.advantages + self.values
