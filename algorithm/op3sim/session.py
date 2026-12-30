"""Plays recorded runs one after the other in a random order, live or as fast as possible."""
import csv
import importlib.util
import random
import statistics
import sys
import threading
import time
import traceback
from pathlib import Path

from .engine import TICKS, Sim

STEP, MAX = 0, float("inf")         # special speeds: advance on request only, no waiting at all


class Playlist:
    """Every chosen run once in a random order, then a new random order, and so on."""

    def __init__(self, indexes, seed):
        self.indexes, self.random, self.left = sorted(indexes), random.Random(seed), []

    def next(self):
        if not self.left:
            self.left = self.random.sample(self.indexes, len(self.indexes))
        return self.left.pop(0)


def load_strategy(path):
    """Import a strategy file. It must define on_tick(sim); on_start(sim) and on_end(sim) are optional."""
    path = Path(path).resolve()
    if not path.is_file():
        raise SystemExit(f"Strategy file not found: {path}")
    sys.path.insert(0, str(path.parent))            # so the file can import its neighbours
    spec = importlib.util.spec_from_file_location("op3_strategy", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["op3_strategy"] = module
    spec.loader.exec_module(module)
    if not callable(getattr(module, "on_tick", None)):
        raise SystemExit(f"{path.name} must define a function on_tick(sim).")
    return module


class Session:
    """status: READY, ACTIVE, PAUSED, STOPPED (between two runs) or FINISHED (all requested runs done)."""

    def __init__(self, recordings, indexes, seed, strategy=None, runs=None, speed=1.0, pause_between=3.0,
                 out=None, settings=None):
        if not indexes:
            raise SystemExit("No recorded run matches this selection.")
        self.recordings, self.seed, self.strategy = recordings, seed, strategy
        self.playlist, self.pool = Playlist(indexes, seed), len(indexes)
        self.runs, self.speed, self.pause_between = runs, speed, pause_between
        self.settings, self.out = settings or {}, out
        self.results, self.number, self.error, self.status = [], 0, "", "READY"
        self.clock = threading.RLock()              # held while a tick is being played
        self.wake = threading.Event()               # cuts a wait short when a control is used
        self._version = 0                           # changes whenever a control is used
        self._load(self.playlist.next())

    # ---- one tick

    def _load(self, index):
        self._index, self._strategy_started = index, False
        sim = Sim(self.recordings.load(index), **self.settings)
        sim.halted = self.status != "ACTIVE"
        self.sim = sim
        self.number += 1

    def _call(self, name):
        hook = getattr(self.strategy, name, None)
        if hook:
            hook(self.sim)

    def advance(self):
        """Play one tick, or open the next run if this one is over."""
        with self.clock:
            if self.status == "FINISHED":
                return
            if self.sim.done:
                self._set("ACTIVE")
                self._load(self.playlist.next())
                return
            if self.strategy and not self._strategy_started:
                self._strategy_started = True
                self._call("on_start")
            self.sim._advance()
            if self.sim.done:
                self._finish_run()
            elif self.sim.tradable:
                self._call("on_tick")

    def _finish_run(self):
        row = {"number": self.number, **self.sim.result()}
        self.results.append(row)
        if self.out:
            new = not Path(self.out).exists()
            with open(self.out, "a", newline="") as f:
                w = csv.DictWriter(f, ["seed"] + list(row))
                if new:
                    w.writeheader()
                w.writerow({"seed": self.seed, **row})
        self._set("FINISHED" if self.runs and len(self.results) >= self.runs else "STOPPED")
        self._call("on_end")

    def _set(self, status):
        self.status = status
        self.sim.halted = status != "ACTIVE"

    # ---- controls

    def _changed(self):
        self._version += 1
        self.wake.set()

    def start(self):
        with self.clock:
            if self.status in ("READY", "PAUSED"):
                self.error = ""
                self._set("ACTIVE")
            elif self.status == "STOPPED":
                self.advance()
            self._changed()

    def pause(self):
        with self.clock:
            if self.status == "ACTIVE":
                self._set("PAUSED")
            self._changed()

    def next_run(self):
        """Leave this run. An unfinished run is not added to the results."""
        self._replace(lambda: self.playlist.next())

    def restart_run(self):
        """Play the same run again from tick 0. A finished attempt stays in the results."""
        self._replace(lambda: self._index)

    def _replace(self, pick):
        with self.clock:
            if self.status == "FINISHED":
                return
            if self.status == "STOPPED":
                self.status = "ACTIVE"
            elif not self.sim.done:
                self.number -= 1
            self.error = ""
            self.sim.halted = True                  # an algorithm still holding this run cannot trade it
            self._load(pick())
            self._changed()

    def set_speed(self, speed):
        with self.clock:
            self.speed = speed
            self._changed()

    def step(self):
        """Advance one tick on request; the clock no longer moves by itself."""
        with self.clock:
            if self.speed != STEP:
                self.set_speed(STEP)
            if self.status in ("READY", "PAUSED"):
                self.start()
            self.advance()

    # ---- loops

    def run_clock(self):
        """Live clock: one tick per second at speed 1, like RIT."""
        due = time.monotonic()
        while True:
            version = self._version
            moving = self.status in ("ACTIVE", "STOPPED") and self.speed != STEP
            if not moving:
                self.wake.wait(0.5)
                self.wake.clear()
                due = time.monotonic()
                continue
            if self.status == "STOPPED":
                wait = 0 if self.speed == MAX else self.pause_between
                due = time.monotonic() + wait
            else:
                due = max(due + 1 / self.speed, time.monotonic() - 0.5)     # catch up after a slow tick
                wait = due - time.monotonic()
            if wait > 0:
                self.wake.wait(wait)
                self.wake.clear()
            with self.clock:
                if version != self._version:        # a control was used meanwhile: start timing again
                    due = time.monotonic()
                    continue
                try:
                    self.advance()
                except Exception as e:              # the strategy failed: keep the dashboard alive
                    traceback.print_exc()
                    self.error = f"{type(e).__name__} at tick {self.sim.tick}: {e}"
                    if self.status == "ACTIVE":
                        self._set("PAUSED")

    def run_all(self):
        """No clock and no dashboard: play self.runs runs as fast as possible."""
        self.start()
        while self.status != "FINISHED":
            self.advance()
        return self.results


def summary(results):
    """Statistics over completed runs."""
    pnl = [r["pnl"] for r in results]
    if not pnl:
        return {"runs": 0}
    return {"runs": len(pnl), "mean": statistics.fmean(pnl), "median": statistics.median(pnl),
            "std": statistics.stdev(pnl) if len(pnl) > 1 else 0.0, "best": max(pnl), "worst": min(pnl),
            "profitable": sum(p > 0 for p in pnl) / len(pnl), "fees": statistics.fmean(r["fees"] for r in results),
            "fines": statistics.fmean(r["fines"] for r in results),
            "ticks_outside_band": statistics.fmean(r["ticks_outside_band"] for r in results),
            "share_outside_band": statistics.fmean(r["ticks_outside_band"] for r in results) / TICKS}
