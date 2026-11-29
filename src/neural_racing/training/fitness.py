"""Progress-oriented fitness scoring."""

from neural_racing.car import Car
from neural_racing.config import FitnessConfig
from neural_racing.tracks import Track


def fitness_score(car: Car, track: Track, config: FitnessConfig) -> float:
    score = car.max_progress * config.progress_weight
    score += car.checkpoints * config.checkpoint_reward
    score -= car.backward_distance * config.backward_penalty
    score -= car.steering_effort * config.steering_penalty
    if car.crashed:
        score -= config.crash_penalty
    if car.finished:
        score += config.finish_reward
    return max(0.0, score)
