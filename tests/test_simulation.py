import math

import numpy as np

from neural_racing.car import Car
from neural_racing.collision import car_is_on_road
from neural_racing.config import PhysicsConfig, SensorConfig
from neural_racing.sensors import cast_sensors, cast_sensors_batch
from neural_racing.tracks import Track


def straight_track():
    return Track.from_waypoints("test", [(100, 300), (450, 300)], 120)


def test_track_geometry_and_progress_projection():
    track = straight_track()
    progress, offset = track.project((260, 315))
    assert 150 < progress < 180
    assert math.isclose(offset, 15, abs_tol=2)
    assert track.length > 300


def test_sensors_return_seven_normalized_distances():
    track = straight_track()
    values, rays = cast_sensors(track.start, 0, track, SensorConfig(max_distance=100))
    assert values.shape == (7,)
    assert len(rays) == 7
    assert (values >= 0).all() and (values <= 1).all()
    assert math.isclose(float(values[0]), 0.6, abs_tol=0.12)


def test_batched_sensors_match_individual_ray_casts():
    track = straight_track()
    positions = [(170, 300), (240, 315)]
    headings = [0.0, 0.2]
    batch, _ = cast_sensors_batch(positions, headings, track, SensorConfig())
    individual = np.stack(
        [cast_sensors(position, heading, track, SensorConfig())[0] for position, heading in zip(positions, headings)]
    )
    np.testing.assert_allclose(batch, individual, atol=1e-6)


def test_collision_check_accepts_road_and_rejects_outside():
    track = straight_track()
    assert car_is_on_road((220, 300), 0, 22, 13, track)
    assert not car_is_on_road((220, 235), 0, 22, 13, track)


def test_car_accelerates_and_steers_without_rendering():
    track = straight_track()
    car = Car(*track.start, 0.0, PhysicsConfig())
    car.step(0.7, 1.0, 1 / 60, track)
    for _ in range(40):
        car.step(0.7, 1.0, 1 / 60, track)
    assert car.speed > 0
    assert car.heading > 0
    assert car.x > track.start[0]
