"""Configurable ray sensors for road-edge perception."""

from __future__ import annotations

import math

import numpy as np

from neural_racing.config import SensorConfig
from neural_racing.tracks import Track


def cast_sensors(position: tuple[float, float], heading: float, track: Track, config: SensorConfig) -> tuple[np.ndarray, list[tuple[tuple[float, float], tuple[float, float]]]]:
    values: list[float] = []
    rays: list[tuple[tuple[float, float], tuple[float, float]]] = []
    angles = [heading + math.radians(degrees) for degrees in config.angles_degrees]
    directions = np.asarray([(math.cos(angle), math.sin(angle)) for angle in angles])
    distances = track.ray_distances(position, directions, config.max_distance)
    for direction, ray_length in zip(directions, distances):
        direction = (float(direction[0]), float(direction[1]))
        ray_length = float(ray_length)
        values.append(max(0.0, min(1.0, ray_length / config.max_distance)))
        rays.append((position, (position[0] + direction[0] * ray_length, position[1] + direction[1] * ray_length)))
    return np.asarray(values, dtype=np.float32), rays
