"""Predefined tracks and track geometry."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np

from neural_racing.geometry import Point, catmull_rom, distance


@dataclass
class Track:
    name: str
    centerline: list[Point]
    width: float

    def __post_init__(self) -> None:
        if len(self.centerline) < 2 or self.width < 30:
            raise ValueError("Track requires a centerline and a road width of at least 30")
        self.cumulative: list[float] = [0.0]
        for a, b in zip(self.centerline, self.centerline[1:]):
            self.cumulative.append(self.cumulative[-1] + distance(a, b))
        self.length = self.cumulative[-1]
        self.left_boundary, self.right_boundary = self._make_boundaries()
        # Extend the road beyond the start and finish so a whole car fits at each line.
        first_tangent = self.tangent_at(0)
        last_tangent = self.tangent_at(self.length)
        cap = self.width * 0.35
        self.left_boundary[0] = (self.left_boundary[0][0] - first_tangent[0] * cap, self.left_boundary[0][1] - first_tangent[1] * cap)
        self.right_boundary[0] = (self.right_boundary[0][0] - first_tangent[0] * cap, self.right_boundary[0][1] - first_tangent[1] * cap)
        self.left_boundary[-1] = (self.left_boundary[-1][0] + last_tangent[0] * cap, self.left_boundary[-1][1] + last_tangent[1] * cap)
        self.right_boundary[-1] = (self.right_boundary[-1][0] + last_tangent[0] * cap, self.right_boundary[-1][1] + last_tangent[1] * cap)
        self.road_polygon = self.left_boundary + list(reversed(self.right_boundary))
        self._boundary_a = np.asarray(self.left_boundary[:-1] + self.right_boundary[:-1], dtype=np.float64)
        self._boundary_b = np.asarray(self.left_boundary[1:] + self.right_boundary[1:], dtype=np.float64)
        self._segments = np.diff(np.asarray(self.centerline, dtype=np.float64), axis=0)
        self._starts = np.asarray(self.centerline[:-1], dtype=np.float64)
        self._segment_lengths = np.linalg.norm(self._segments, axis=1)

    @classmethod
    def from_waypoints(cls, name: str, waypoints: list[Point], width: float) -> "Track":
        return cls(name, catmull_rom(waypoints, samples_per_segment=12), width)

    def _make_boundaries(self) -> tuple[list[Point], list[Point]]:
        left: list[Point] = []
        right: list[Point] = []
        half = self.width / 2
        for index, (x, y) in enumerate(self.centerline):
            previous = self.centerline[max(0, index - 1)]
            following = self.centerline[min(len(self.centerline) - 1, index + 1)]
            dx, dy = following[0] - previous[0], following[1] - previous[1]
            magnitude = math.hypot(dx, dy) or 1.0
            nx, ny = -dy / magnitude, dx / magnitude
            left.append((x + nx * half, y + ny * half))
            right.append((x - nx * half, y - ny * half))
        return left, right

    @property
    def start(self) -> Point:
        return self.centerline[0]

    @property
    def finish(self) -> Point:
        return self.centerline[-1]

    def tangent_at(self, progress: float) -> Point:
        index = self._segment_index(progress)
        a, b = self.centerline[index], self.centerline[index + 1]
        angle = math.atan2(b[1] - a[1], b[0] - a[0])
        return math.cos(angle), math.sin(angle)

    def _segment_index(self, progress: float) -> int:
        for index in range(len(self.cumulative) - 1):
            if self.cumulative[index + 1] >= progress:
                return index
        return len(self.cumulative) - 2

    def project(self, point: Point) -> tuple[float, float]:
        """Return nearest centerline progress and lateral distance."""
        p = np.asarray(point, dtype=np.float64)
        lengths_sq = np.maximum(np.einsum("ij,ij->i", self._segments, self._segments), 1e-12)
        t = np.clip(np.einsum("ij,ij->i", p - self._starts, self._segments) / lengths_sq, 0, 1)
        projected = self._starts + self._segments * t[:, None]
        distances_sq = np.einsum("ij,ij->i", p - projected, p - projected)
        index = int(np.argmin(distances_sq))
        return self.cumulative[index] + self._segment_lengths[index] * t[index], float(np.sqrt(distances_sq[index]))

    def ray_distance(self, origin: Point, direction: Point, max_distance: float) -> float:
        """Cast against both road edges and return the nearest valid distance."""
        from neural_racing.geometry import ray_segment_distance

        best = max_distance
        found = False
        for boundary in (self.left_boundary, self.right_boundary):
            for a, b in zip(boundary, boundary[1:]):
                hit = ray_segment_distance(origin, direction, a, b)
                if hit is not None and hit <= best:
                    best, found = hit, True
        return best if found else max_distance

    def ray_distances(self, origin: Point, directions: np.ndarray, max_distance: float) -> np.ndarray:
        """Vectorized ray casts against both boundaries for all car sensors."""
        d = np.asarray(directions, dtype=np.float64)
        q = self._boundary_a[None, :, :] - np.asarray(origin, dtype=np.float64)[None, None, :]
        s = self._boundary_b - self._boundary_a
        den = d[:, None, 0] * s[None, :, 1] - d[:, None, 1] * s[None, :, 0]
        valid_den = np.abs(den) > 1e-10
        safe_den = np.where(valid_den, den, 1.0)
        t = (q[:, :, 0] * s[None, :, 1] - q[:, :, 1] * s[None, :, 0]) / safe_den
        u = (q[:, :, 0] * d[:, None, 1] - q[:, :, 1] * d[:, None, 0]) / safe_den
        valid = valid_den & (t >= 0) & (u >= 0) & (u <= 1) & (t <= max_distance)
        hits = np.where(valid, t, np.inf)
        return np.minimum(np.min(hits, axis=1), max_distance)


def predefined_tracks() -> list[Track]:
    return [
        Track.from_waypoints("Beginner Circuit", [(90, 140), (300, 140), (570, 140), (790, 175), (955, 300), (955, 485), (810, 590), (570, 590), (360, 515), (170, 515), (105, 635), (270, 745), (560, 745), (810, 710), (990, 640)], 116),
        Track.from_waypoints("Intermediate S", [(95, 170), (300, 150), (480, 240), (650, 390), (825, 500), (980, 430), (965, 265), (790, 170), (610, 210), (465, 385), (310, 560), (160, 615), (115, 740), (330, 770), (575, 700), (805, 755), (995, 675)], 94),
        Track.from_waypoints("Advanced Hairpins", [(90, 145), (300, 135), (450, 210), (430, 360), (255, 390), (205, 250), (365, 175), (625, 190), (820, 295), (920, 450), (825, 570), (625, 535), (545, 395), (675, 330), (835, 405), (920, 600), (790, 745), (560, 700), (400, 610), (245, 700), (120, 640), (140, 500)], 76),
    ]


def random_track(seed: int | None = None) -> Track:
    """Create a deterministic, non-self-crossing serpentine track."""
    rng = random.Random(seed)
    points: list[Point] = []
    for i in range(7):
        x = 100 + i * 145
        y = 145 + (i % 2) * 470 + rng.uniform(-70, 70)
        points.append((x, y))
    points.extend([(1030, 350 + rng.uniform(-80, 80)), (920, 745)])
    return Track.from_waypoints("Random Run", points, rng.uniform(82, 108))
