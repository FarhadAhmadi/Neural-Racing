"""Fixed-step multi-car generation runner."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from neural_racing.ai.evolution import Evolution, GenerationStats
from neural_racing.ai.network import batched_actions
from neural_racing.car import Car
from neural_racing.config import AppConfig
from neural_racing.sensors import cast_sensors_batch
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
        count = len(self.evolution.population)
        columns = int(np.ceil(np.sqrt(count)))
        rows = int(np.ceil(count / columns))
        grid_end = min(self.track.start_progress, max(18.0, self.track.start_progress - 24.0))
        first_progress = min(grid_end, max(18.0, grid_end - max(rows - 1, 0) * 18.0))
        progress_step = (grid_end - first_progress) / max(rows - 1, 1)
        lane_spacing = self.track.width / (columns + 1)
        self.cars = []
        for index in range(count):
            row, column = divmod(index, columns)
            progress = first_progress + row * progress_step
            center = self.track.point_at(progress)
            tangent = self.track.tangent_at(progress)
            heading = float(np.arctan2(tangent[1], tangent[0]))
            normal = (-tangent[1], tangent[0])
            lateral = (column - (columns - 1) / 2) * lane_spacing
            position = (center[0] + normal[0] * lateral, center[1] + normal[1] * lateral)
            car = Car(position[0], position[1], heading, self.config.physics)
            car.progress, _ = self.track.project(position, progress_hint=progress)
            car.previous_progress = car.progress
            car.max_progress = car.progress
            car.initial_progress = car.progress
            car.checkpoints = int(10 * car.progress / max(self.track.length, 1))
            car.initial_checkpoints = car.checkpoints
            self.cars.append(car)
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
            live_cars = [self.cars[i] for i in live_indices]
            observations, _ = cast_sensors_batch(
                [car.position for car in live_cars],
                [car.heading for car in live_cars],
                self.track,
                self.config.sensors,
                include_rays=False,
            )
            for car, values in zip(live_cars, observations):
                car.sensor_values = values
                car.sensor_rays = None
            actions = batched_actions([self.evolution.population[i] for i in live_indices], observations)
            for car, action in zip(live_cars, actions):
                car.integrate(float(action[0]), float(action[1]), dt)
            projections = self.track.project_population(
                [car.position for car in live_cars],
                [car.progress for car in live_cars],
            )
            for car, projection in zip(live_cars, projections):
                car.progress = float(projection[0])
                car.update_track_state(self.track, float(projection[1]))
        self.elapsed += dt
        generation_done = not live_indices or all(car.crashed or car.finished for car in self.cars)
        time_limit_reached = self.elapsed >= self.config.generation_time_limit
        if generation_done or time_limit_reached:
            self.finish_generation()

    def finish_generation(self) -> GenerationStats:
        scores = [fitness_score(car, self.track, self.config.fitness) for car in self.cars]
        distances = [max(0.0, car.max_progress - car.initial_progress) for car in self.cars]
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
            best_distance=max(
                (max(0.0, c.max_progress - c.initial_progress) for c in self.cars),
                default=0.0,
            ),
            last_stats=self.last_stats,
        )
