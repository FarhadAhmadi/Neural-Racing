"""Configurable ray sensors for road-edge perception."""

from __future__ import annotations

import math

import numpy as np

from neural_racing.config import SensorConfig
from neural_racing.tracks import Track


def cast_sensors(
    position: tuple[float, float],
    heading: float,
    track: Track,
    config: SensorConfig,
) -> tuple[np.ndarray, list[tuple[tuple[float, float], tuple[float, float]]]]:
    values, all_rays = cast_sensors_batch([position], [heading], track, config)
    return values[0], all_rays[0]


def cast_sensors_batch(
    positions: list[tuple[float, float]],
    headings: list[float],
    track: Track,
    config: SensorConfig,
    include_rays: bool = True,
) -> tuple[np.ndarray, list[list[tuple[tuple[float, float], tuple[float, float]]]] | None]:
    base_angles = np.radians(np.asarray(config.angles_degrees, dtype=np.float64))
    angles = np.asarray(headings, dtype=np.float64)[:, None] + base_angles[None, :]
    directions = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
    distances = track.ray_distances_batch(positions, directions, config.max_distance)
    values = np.clip(distances / config.max_distance, 0, 1).astype(np.float32)
    if not include_rays:
        return values, None
    all_rays = []
    for position, car_directions, car_distances in zip(positions, directions, distances):
        car_rays = []
        for direction, length in zip(car_directions, car_distances):
            endpoint = (position[0] + direction[0] * length, position[1] + direction[1] * length)
            car_rays.append((position, endpoint))
        all_rays.append(car_rays)
    return values, all_rays
