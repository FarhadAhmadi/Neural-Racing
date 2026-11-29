"""Small geometry helpers used by sensors, tracks, and collision checks."""

from __future__ import annotations

import math
from collections.abc import Sequence

Point = tuple[float, float]


def distance(a: Point, b: Point) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


def point_in_polygon(point: Point, polygon: Sequence[Point]) -> bool:
    """Return whether a point is inside a polygon using a ray-crossing test."""
    x, y = point
    inside = False
    j = len(polygon) - 1
    for i, (xi, yi) in enumerate(polygon):
        xj, yj = polygon[j]
        if (yi > y) != (yj > y):
            crossing_x = (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi
            if x < crossing_x:
                inside = not inside
        j = i
    return inside


def points_in_polygon(points: Sequence[Point], polygon: Sequence[Point]):
    """Vectorized ray-crossing check for several points against one polygon."""
    import numpy as np

    query = np.asarray(points, dtype=np.float64)
    vertices = np.asarray(polygon, dtype=np.float64)
    x, y = query[:, 0], query[:, 1]
    xi, yi = vertices[:, 0], vertices[:, 1]
    xj, yj = np.roll(xi, 1), np.roll(yi, 1)
    crosses = (yi[None, :] > y[:, None]) != (yj[None, :] > y[:, None])
    denominator = np.where(yj != yi, yj - yi, 1e-12)
    crossing_x = (xj - xi)[None, :] * (y[:, None] - yi[None, :]) / denominator[None, :] + xi[None, :]
    return np.logical_xor.reduce(crosses & (x[:, None] < crossing_x), axis=1)


def ray_segment_distance(origin: Point, direction: Point, a: Point, b: Point) -> float | None:
    """Distance from a ray to a segment intersection, if one exists."""
    ox, oy = origin
    dx, dy = direction
    ax, ay = a
    sx, sy = b[0] - ax, b[1] - ay
    denominator = dx * sy - dy * sx
    if abs(denominator) < 1e-10:
        return None
    qx, qy = ax - ox, ay - oy
    ray_t = (qx * sy - qy * sx) / denominator
    segment_u = (qx * dy - qy * dx) / denominator
    if ray_t >= 0 and 0 <= segment_u <= 1:
        return ray_t
    return None


def catmull_rom(points: Sequence[Point], samples_per_segment: int = 16) -> list[Point]:
    """Smooth a waypoint list while keeping its first and last points."""
    if len(points) < 2:
        raise ValueError("A track needs at least two waypoints")
    extended = [points[0], *points, points[-1]]
    result: list[Point] = []
    for index in range(1, len(extended) - 2):
        p0, p1, p2, p3 = extended[index - 1 : index + 3]
        for step in range(samples_per_segment):
            t = step / samples_per_segment
            t2, t3 = t * t, t * t * t
            x = 0.5 * (
                (2 * p1[0])
                + (-p0[0] + p2[0]) * t
                + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2
                + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3
            )
            y = 0.5 * (
                (2 * p1[1])
                + (-p0[1] + p2[1]) * t
                + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2
                + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3
            )
            result.append((x, y))
    result.append(points[-1])
    return result
