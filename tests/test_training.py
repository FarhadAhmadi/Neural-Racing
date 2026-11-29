import numpy as np

from neural_racing.ai.network import PolicyNetwork
from neural_racing.car import Car
from neural_racing.config import FitnessConfig, PhysicsConfig
from neural_racing.tracks import Track
from neural_racing.training.checkpoint import save_checkpoint
from neural_racing.training.fitness import fitness_score
from neural_racing.ai.network import load_genome


def test_fitness_rewards_progress_and_finish():
    track = Track.from_waypoints("test", [(100, 300), (450, 300)], 120)
    baseline = Car(100, 300, 0, PhysicsConfig())
    progress = Car(100, 300, 0, baseline.physics, max_progress=150, checkpoints=3)
    finished = Car(100, 300, 0, baseline.physics, max_progress=track.length, checkpoints=10, finished=True)
    cfg = FitnessConfig()
    assert fitness_score(progress, track, cfg) > fitness_score(baseline, track, cfg)
    assert fitness_score(finished, track, cfg) > fitness_score(progress, track, cfg)


def test_checkpoint_round_trip(tmp_path):
    genome = np.zeros(PolicyNetwork().parameter_count, dtype=np.float32)
    path = tmp_path / "best.pt"
    save_checkpoint(path, genome, 7, 120.5, "Beginner", 23)
    loaded, metadata = load_genome(str(path))
    np.testing.assert_array_equal(loaded, genome)
    assert metadata["generation"] == 7
    assert metadata["fitness"] == 120.5


def test_track_catalog_and_random_track_are_valid():
    from neural_racing.tracks import predefined_tracks, random_track

    tracks = predefined_tracks()
    assert len(tracks) >= 3
    assert all(track.length > 300 and track.width >= 30 for track in tracks)
    random_a = random_track(10)
    random_b = random_track(10)
    assert random_a.centerline == random_b.centerline
