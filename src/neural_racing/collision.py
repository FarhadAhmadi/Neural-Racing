"""Car-to-road collision checks independent of Pygame rendering."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from neural_racing.geometry import Point

if TYPE_CHECKING:
    from neural_racing.tracks import Track


def car_corners(position: Point, heading: float, length: float, width: float) -> list[Point]:
    forward = (math.cos(heading), math.sin(heading))
    side = (-forward[1], forward[0])
    return [
        (position[0] + f * forward[0] + s * side[0], position[1] + f * forward[1] + s * side[1])
        for f, s in ((length/2, width/2), (length/2, -width/2), (-length/2, -width/2), (-length/2, width/2))
    ]


def car_is_on_road(
    position: Point,
    heading: float,
    length: float,
    width: float,
    track: "Track",
    progress_hint: float | None = None,
    center_lateral_distance: float | None = None,
) -> bool:
    """Check the oriented car footprint against its local road corridor."""
    if center_lateral_distance is None:
        progress, center_lateral_distance = track.project(position, progress_hint=progress_hint)
    else:
        progress = progress_hint or 0.0
    tangent = track.tangent_at(progress)
    road_heading = math.atan2(tangent[1], tangent[0])
    relative_heading = heading - road_heading
    lateral_extent = (
        abs(math.sin(relative_heading)) * length / 2
        + abs(math.cos(relative_heading)) * width / 2
    )
    return center_lateral_distance + lateral_extent <= track.width / 2
