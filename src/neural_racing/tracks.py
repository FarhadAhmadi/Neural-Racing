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
        self._cumulative = np.asarray(self.cumulative, dtype=np.float64)
        self.start_progress = min(180.0, self.length * 0.08)
        self.left_boundary, self.right_boundary = self._make_boundaries()
        # Extend the road beyond the start and finish so a whole car fits at each line.
        first_tangent = self.tangent_at(0)
        last_tangent = self.tangent_at(self.length)
        cap = self.width * 0.35
        self.left_boundary[0] = (
            self.left_boundary[0][0] - first_tangent[0] * cap,
            self.left_boundary[0][1] - first_tangent[1] * cap,
        )
        self.right_boundary[0] = (
            self.right_boundary[0][0] - first_tangent[0] * cap,
            self.right_boundary[0][1] - first_tangent[1] * cap,
        )
        self.left_boundary[-1] = (
            self.left_boundary[-1][0] + last_tangent[0] * cap,
            self.left_boundary[-1][1] + last_tangent[1] * cap,
        )
        self.right_boundary[-1] = (
            self.right_boundary[-1][0] + last_tangent[0] * cap,
            self.right_boundary[-1][1] + last_tangent[1] * cap,
        )
        self.road_polygon = self.left_boundary + list(reversed(self.right_boundary))
        self._boundary_a = np.asarray(self.left_boundary[:-1] + self.right_boundary[:-1], dtype=np.float64)
        self._boundary_b = np.asarray(self.left_boundary[1:] + self.right_boundary[1:], dtype=np.float64)
        self._cell_size = 128.0
        self._boundary_grid: dict[tuple[int, int], list[int]] = {}
        for index, (a, b) in enumerate(zip(self._boundary_a, self._boundary_b)):
            x0, x1 = sorted((math.floor(a[0] / self._cell_size), math.floor(b[0] / self._cell_size)))
            y0, y1 = sorted((math.floor(a[1] / self._cell_size), math.floor(b[1] / self._cell_size)))
            for cell_x in range(x0, x1 + 1):
                for cell_y in range(y0, y1 + 1):
                    self._boundary_grid.setdefault((cell_x, cell_y), []).append(index)
        self._segments = np.diff(np.asarray(self.centerline, dtype=np.float64), axis=0)
        self._starts = np.asarray(self.centerline[:-1], dtype=np.float64)
        self._segment_lengths = np.linalg.norm(self._segments, axis=1)
        self._segment_lengths_sq = np.maximum(np.einsum("ij,ij->i", self._segments, self._segments), 1e-12)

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
        return self.point_at(self.start_progress)

    @property
    def finish(self) -> Point:
        return self.centerline[-1]

    def tangent_at(self, progress: float) -> Point:
        index = self._segment_index(progress)
        a, b = self.centerline[index], self.centerline[index + 1]
        angle = math.atan2(b[1] - a[1], b[0] - a[0])
        return math.cos(angle), math.sin(angle)

    def point_at(self, progress: float) -> Point:
        index = self._segment_index(progress)
        a, b = self.centerline[index], self.centerline[index + 1]
        segment_length = self._segment_lengths[index]
        fraction = (progress - self.cumulative[index]) / (segment_length or 1.0)
        return (float(a[0] + (b[0] - a[0]) * fraction), float(a[1] + (b[1] - a[1]) * fraction))

    def _segment_index(self, progress: float) -> int:
        for index in range(len(self.cumulative) - 1):
            if self.cumulative[index + 1] >= progress:
                return index
        return len(self.cumulative) - 2

    def project(self, point: Point, progress_hint: float | None = None) -> tuple[float, float]:
        """Return nearest centerline progress and lateral distance.

        A local hint keeps close parallel hairpin sections from looking like a
        sudden jump forward or backward along the course.
        """
        progress, lateral = self.project_population([point], None if progress_hint is None else [progress_hint])[0]
        return float(progress), float(lateral)

    def project_many(self, points: list[Point], progress_hint: float | None = None) -> np.ndarray:
        """Project several nearby points in one vectorized pass."""
        hints = None if progress_hint is None else [progress_hint] * len(points)
        return self.project_population(points, hints)

    def project_population(
        self,
        points: list[Point],
        progress_hints: list[float] | None = None,
    ) -> np.ndarray:
        """Project many cars, each within its own local progress window."""
        query = np.asarray(points, dtype=np.float64)
        if len(query) == 0:
            return np.empty((0, 2), dtype=np.float64)
        if progress_hints is None:
            candidate_mask = np.ones((len(query), len(self._segments)), dtype=bool)
        else:
            hints = np.asarray(progress_hints, dtype=np.float64)
            candidate_mask = (
                (self._cumulative[:-1][None, :] <= hints[:, None] + 55)
                & (self._cumulative[1:][None, :] >= hints[:, None] - 55)
            )
            empty_rows = ~candidate_mask.any(axis=1)
            candidate_mask[empty_rows] = True
        offsets = query[:, None, :] - self._starts[None, :, :]
        t = np.clip(
            np.einsum("pni,ni->pn", offsets, self._segments) / self._segment_lengths_sq[None, :],
            0,
            1,
        )
        projected = self._starts[None, :, :] + self._segments[None, :, :] * t[:, :, None]
        deltas = query[:, None, :] - projected
        distances_sq = np.einsum("pni,pni->pn", deltas, deltas)
        distances_sq = np.where(candidate_mask, distances_sq, np.inf)
        local_indices = np.argmin(distances_sq, axis=1)
        rows = np.arange(len(query))
        progresses = self._cumulative[local_indices] + self._segment_lengths[local_indices] * t[rows, local_indices]
        lateral_distances = np.sqrt(distances_sq[rows, local_indices])
        return np.column_stack((progresses, lateral_distances))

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
        batched_directions = np.asarray(directions, dtype=np.float64)[None, :, :]
        return self.ray_distances_batch([origin], batched_directions, max_distance)[0]

    def ray_distances_batch(
        self,
        origins: list[Point],
        directions: np.ndarray,
        max_distance: float,
    ) -> np.ndarray:
        """Cast every car's sensor rays in one batched intersection pass."""
        d = np.asarray(directions, dtype=np.float64)
        o = np.asarray(origins, dtype=np.float64)
        candidate_lists = []
        for x, y in o:
            x0 = math.floor((x - max_distance) / self._cell_size)
            x1 = math.floor((x + max_distance) / self._cell_size)
            y0 = math.floor((y - max_distance) / self._cell_size)
            y1 = math.floor((y + max_distance) / self._cell_size)
            candidates = {
                segment
                for cell_x in range(x0, x1 + 1)
                for cell_y in range(y0, y1 + 1)
                for segment in self._boundary_grid.get((cell_x, cell_y), ())
            }
            candidate_lists.append(sorted(candidates))
        max_candidates = max(map(len, candidate_lists), default=0)
        if max_candidates == 0:
            return np.full(d.shape[:2], max_distance, dtype=np.float64)
        candidate_indices = np.zeros((len(o), max_candidates), dtype=np.int32)
        candidate_mask = np.zeros((len(o), max_candidates), dtype=bool)
        for row, candidates in enumerate(candidate_lists):
            count = len(candidates)
            candidate_indices[row, :count] = candidates
            candidate_mask[row, :count] = True
        segment_a = self._boundary_a[candidate_indices]
        segment_b = self._boundary_b[candidate_indices]
        q = segment_a[:, None, :, :] - o[:, None, None, :]
        s = segment_b - segment_a
        den = d[:, :, None, 0] * s[:, None, :, 1] - d[:, :, None, 1] * s[:, None, :, 0]
        valid_den = np.abs(den) > 1e-10
        safe_den = np.where(valid_den, den, 1.0)
        t = (q[:, :, :, 0] * s[:, None, :, 1] - q[:, :, :, 1] * s[:, None, :, 0]) / safe_den
        u = (q[:, :, :, 0] * d[:, :, None, 1] - q[:, :, :, 1] * d[:, :, None, 0]) / safe_den
        valid = (
            valid_den
            & candidate_mask[:, None, :]
            & (t >= 0)
            & (u >= 0)
            & (u <= 1)
            & (t <= max_distance)
        )
        hits = np.where(valid, t, np.inf)
        return np.minimum(np.min(hits, axis=2), max_distance)


def predefined_tracks() -> list[Track]:
    return [
        Track.from_waypoints(
            "Beginner Circuit",
            [
                (90, 140), (300, 140), (570, 140), (790, 175), (955, 300),
                (955, 485), (810, 590), (570, 590), (360, 515), (170, 515),
                (105, 635), (270, 745), (560, 745), (810, 710), (990, 640),
            ],
            116,
        ),
        Track.from_waypoints(
            "Intermediate S",
            [
                (95, 170), (150, 150), (205, 190), (260, 300), (315, 430),
                (370, 560), (425, 640), (480, 665), (535, 620), (590, 500),
                (645, 380), (700, 270), (755, 190), (810, 170), (865, 230),
                (920, 360), (975, 500), (1030, 610),
            ],
            94,
        ),
        Track.from_waypoints(
            "Advanced Hairpins",
            [
                (90, 145), (145, 150), (200, 190), (255, 300), (310, 450),
                (365, 600), (420, 710), (475, 730), (530, 660), (585, 520),
                (640, 380), (695, 240), (750, 135), (805, 125), (860, 190),
                (915, 320), (970, 480), (1025, 640),
            ],
            76,
        ),
    ]


def random_track(seed: int | None = None) -> Track:
    """Create a deterministic, non-self-crossing serpentine track."""
    rng = random.Random(seed)
    points: list[Point] = []
    for i in range(7):
        x = 100 + i * 145
        y = 145 + (i % 2) * 470 + rng.uniform(-70, 70)
        points.append((x, y))
    points.append((1030, 370 + rng.uniform(-85, 85)))
    return Track.from_waypoints("Random Run", points, rng.uniform(82, 108))
