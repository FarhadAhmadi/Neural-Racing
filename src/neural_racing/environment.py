"""Single-agent observation/action/step adapter for future controller experiments."""

from __future__ import annotations

import math

import numpy as np

from neural_racing.car import Car
from neural_racing.config import AppConfig
from neural_racing.tracks import Track


class RacingEnvironment:
    """A small headless environment with Gym-like reset and step semantics."""

    def __init__(self, track: Track, config: AppConfig | None = None):
        self.track = track
        self.config = config or AppConfig()
        self.car: Car | None = None
        self.done = False

    def reset(self) -> np.ndarray:
        tangent = self.track.tangent_at(0)
        self.car = Car(
            self.track.start[0],
            self.track.start[1],
            math.atan2(tangent[1], tangent[0]),
            self.config.physics,
        )
        self.done = False
        return self.car.observe(self.track, self.config.sensors).copy()

    def step(
        self,
        action: tuple[float, float],
    ) -> tuple[np.ndarray, float, bool, dict[str, float | bool]]:
        if self.car is None:
            raise RuntimeError("Call reset() before step()")
        if self.done:
            raise RuntimeError("Episode ended; call reset() before stepping again")
        before = self.car.max_progress
        self.car.step(action[0], action[1], self.config.fixed_dt, self.track)
        observation = self.car.observe(self.track, self.config.sensors).copy()
        progress_delta = self.car.max_progress - before
        reward = progress_delta
        if self.car.crashed:
            reward -= self.config.fitness.crash_penalty
        if self.car.finished:
            reward += self.config.fitness.finish_reward
        self.done = self.car.crashed or self.car.finished
        return observation, float(reward), self.done, {
            "progress": self.car.max_progress,
            "crashed": self.car.crashed,
            "finished": self.car.finished,
        }
