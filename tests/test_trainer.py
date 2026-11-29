from dataclasses import replace

from neural_racing.collision import car_is_on_road
from neural_racing.config import AppConfig, EvolutionConfig
from neural_racing.tracks import predefined_tracks
from neural_racing.training.trainer import Trainer


def test_population_spawns_on_grid_behind_start_line():
    config = replace(
        AppConfig(),
        evolution=replace(EvolutionConfig(), population_size=20),
    )
    track = predefined_tracks()[2]
    trainer = Trainer(config, track)

    assert len(trainer.cars) == 20
    assert trainer.summary.best_distance == 0
    assert all(car.max_progress == car.initial_progress for car in trainer.cars)
    assert all(car.progress < track.start_progress - 10 for car in trainer.cars)
    assert all(
        car_is_on_road(
            car.position,
            car.heading,
            car.physics.car_length,
            car.physics.car_width,
            track,
            progress_hint=car.progress,
        )
        for car in trainer.cars
    )


def test_trainer_runs_batched_actions_and_advances_generation():
    config = replace(
        AppConfig(),
        generation_time_limit=0.25,
        evolution=replace(EvolutionConfig(), population_size=100),
    )
    trainer = Trainer(config, predefined_tracks()[0])

    trainer.update(20)

    assert trainer.evolution.generation >= 2
    assert trainer.evolution.history
    assert len(trainer.evolution.population) == 100
