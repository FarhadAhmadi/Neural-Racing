"""Lightweight, renderer-independent car physics."""

from __future__ import annotations

import math
from dataclasses import dataclass

from neural_racing.collision import car_is_on_road
from neural_racing.config import PhysicsConfig, SensorConfig
from neural_racing.sensors import cast_sensors
from neural_racing.tracks import Track


@dataclass
class Car:
    x: float
    y: float
    heading: float
    physics: PhysicsConfig
    speed: float = 0.0
    crashed: bool = False
    finished: bool = False
    progress: float = 0.0
    max_progress: float = 0.0
    initial_progress: float = 0.0
    steering_effort: float = 0.0
    backward_distance: float = 0.0
    checkpoints: int = 0
    initial_checkpoints: int = 0
    previous_progress: float = 0.0
    sensor_values: object | None = None
    sensor_rays: object | None = None

    @property
    def position(self) -> tuple[float, float]:
        return self.x, self.y

    def observe(self, track: Track, sensors: SensorConfig):
        self.sensor_values, self.sensor_rays = cast_sensors(self.position, self.heading, track, sensors)
        return self.sensor_values

    def step(self, steering: float, throttle: float, dt: float, track: Track) -> None:
        if self.crashed or self.finished:
            return
        self.integrate(steering, throttle, dt)
        self.progress, lateral_distance = track.project(self.position, progress_hint=self.progress)
        self.update_track_state(track, lateral_distance)

    def integrate(self, steering: float, throttle: float, dt: float) -> None:
        """Apply controls and advance physics without querying track geometry."""
        if self.crashed or self.finished:
            return
        steering = max(-1.0, min(1.0, float(steering)))
        throttle = max(0.0, min(1.0, float(throttle)))
        self.steering_effort += abs(steering) * dt
        self.speed += (throttle * self.physics.acceleration - self.physics.drag * self.speed) * dt
        self.speed = max(0.0, min(self.physics.max_speed, self.speed))
        speed_factor = 0.22 + 0.78 * self.speed / self.physics.max_speed
        self.heading += steering * self.physics.steering_rate * speed_factor * dt
        self.x += math.cos(self.heading) * self.speed * dt
        self.y += math.sin(self.heading) * self.speed * dt

    def update_track_state(self, track: Track, lateral_distance: float) -> None:
        """Update course progress, checkpoints, finish, and wall collision."""
        delta = self.progress - self.previous_progress
        if delta < -0.2:
            self.backward_distance += -delta
        self.max_progress = max(self.max_progress, self.progress)
        self.checkpoints = max(self.checkpoints, int(10 * self.max_progress / max(track.length, 1)))
        self.previous_progress = self.progress
        if self.progress >= track.length - 15 and math.dist(self.position, track.finish) < track.width * 0.7:
            self.finished = True
        elif not car_is_on_road(
            self.position,
            self.heading,
            self.physics.car_length,
            self.physics.car_width,
            track,
            progress_hint=self.progress,
            center_lateral_distance=lateral_distance,
        ):
            self.crashed = True
