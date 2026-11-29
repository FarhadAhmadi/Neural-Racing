"""Fixed-step multi-car generation runner."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from neural_racing.ai.evolution import Evolution, GenerationStats
from neural_racing.ai.network import batched_actions
from neural_racing.car import Car
from neural_racing.config import AppConfig
from neural_racing.training.fitness import fitness_score
from neural_racing.tracks import Track


@dataclass
class TrainingSummary:
    generation: int
    alive: int
    crashed: int
    finished: int
    elapsed: float
    best_distance: float
    last_stats: GenerationStats | None


class Trainer:
    def __init__(self, config: AppConfig, track: Track):
        self.config = config
        self.track = track
        self.evolution = Evolution(config.evolution)
        self.last_stats: GenerationStats | None = None
        self.elapsed = 0.0
        self.cars: list[Car] = []
        self._spawn_generation()

    def _spawn_generation(self) -> None:
        heading = np.arctan2(self.track.centerline[1][1] - self.track.start[1], self.track.centerline[1][0] - self.track.start[0])
        self.cars = [Car(self.track.start[0], self.track.start[1], float(heading), self.config.physics) for _ in self.evolution.population]
        self.elapsed = 0.0

    def set_track(self, track: Track) -> None:
        self.track = track
        self._spawn_generation()

    def update(self, steps: int = 1) -> None:
        for _ in range(steps):
            self._step_once()

    def _step_once(self) -> None:
        dt = self.config.fixed_dt
        live_indices = [i for i, car in enumerate(self.cars) if not (car.crashed or car.finished)]
        if live_indices:
            observations = np.stack([self.cars[i].observe(self.track, self.config.sensors) for i in live_indices])
            actions = batched_actions([self.evolution.population[i] for i in live_indices], observations)
            for index, action in zip(live_indices, actions):
                self.cars[index].step(float(action[0]), float(action[1]), dt, self.track)
        self.elapsed += dt
        if not live_indices or all(car.crashed or car.finished for car in self.cars) or self.elapsed >= self.config.generation_time_limit:
            self.finish_generation()

    def finish_generation(self) -> GenerationStats:
        scores = [fitness_score(car, self.track, self.config.fitness) for car in self.cars]
        distances = [car.max_progress for car in self.cars]
        self.last_stats = self.evolution.evolve(scores, distances)
        self._spawn_generation()
        return self.last_stats

    @property
    def summary(self) -> TrainingSummary:
        return TrainingSummary(
            generation=self.evolution.generation,
            alive=sum(not c.crashed and not c.finished for c in self.cars),
            crashed=sum(c.crashed for c in self.cars),
            finished=sum(c.finished for c in self.cars),
            elapsed=self.elapsed,
            best_distance=max((c.max_progress for c in self.cars), default=0.0),
            last_stats=self.last_stats,
        )
