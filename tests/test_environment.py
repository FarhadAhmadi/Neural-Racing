import numpy as np
import pytest

from neural_racing.environment import RacingEnvironment
from neural_racing.tracks import Track


def test_environment_exposes_reset_and_step_observations():
    track = Track.from_waypoints("test", [(100, 300), (450, 300)], 120)
    environment = RacingEnvironment(track)

    with pytest.raises(RuntimeError):
        environment.step((0.0, 1.0))

    observation = environment.reset()
    next_observation, reward, done, info = environment.step((0.0, 1.0))
    assert observation.shape == (7,)
    assert next_observation.shape == (7,)
    assert np.isfinite(reward)
    assert not done
    assert info["progress"] >= 0

