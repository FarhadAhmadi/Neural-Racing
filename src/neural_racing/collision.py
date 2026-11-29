"""Car-to-road collision checks independent of Pygame rendering."""

from __future__ import annotations

import math

from neural_racing.geometry import Point, points_in_polygon


def car_corners(position: Point, heading: float, length: float, width: float) -> list[Point]:
    forward = (math.cos(heading), math.sin(heading))
    side = (-forward[1], forward[0])
    return [
        (position[0] + f * forward[0] + s * side[0], position[1] + f * forward[1] + s * side[1])
        for f, s in ((length/2, width/2), (length/2, -width/2), (-length/2, -width/2), (-length/2, width/2))
    ]


def car_is_on_road(position: Point, heading: float, length: float, width: float, road_polygon: list[Point]) -> bool:
    return bool(points_in_polygon(car_corners(position, heading, length, width), road_polygon).all())
