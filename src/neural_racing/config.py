"""Typed, centralized simulation settings."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class SensorConfig:
    angles_degrees: tuple[float, ...] = (-90, -60, -35, 0, 35, 60, 90)
    max_distance: float = 190.0


@dataclass(frozen=True)
class PhysicsConfig:
    acceleration: float = 180.0
    max_speed: float = 210.0
    drag: float = 0.74
    steering_rate: float = 2.25
    car_length: float = 22.0
    car_width: float = 13.0


@dataclass(frozen=True)
class EvolutionConfig:
    population_size: int = 100
    elite_count: int = 5
    tournament_size: int = 5
    mutation_rate: float = 0.055
    mutation_strength: float = 0.24
    seed: int = 23


@dataclass(frozen=True)
class FitnessConfig:
    progress_weight: float = 1.8
    checkpoint_reward: float = 22.0
    finish_reward: float = 900.0
    crash_penalty: float = 8.0
    steering_penalty: float = 1.3
    backward_penalty: float = 2.0


@dataclass(frozen=True)
class AppConfig:
    window_width: int = 1440
    window_height: int = 900
    fps: int = 60
    fixed_dt: float = 1 / 60
    generation_time_limit: float = 42.0
    speeds: tuple[int, ...] = (1, 5, 10, 20)
    sensors: SensorConfig = field(default_factory=SensorConfig)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    evolution: EvolutionConfig = field(default_factory=EvolutionConfig)
    fitness: FitnessConfig = field(default_factory=FitnessConfig)
