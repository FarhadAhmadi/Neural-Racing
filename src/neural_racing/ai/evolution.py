"""Genetic selection, crossover, mutation, and generation statistics."""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch

from neural_racing.ai.network import PolicyNetwork, flatten_parameters
from neural_racing.config import EvolutionConfig


@dataclass
class GenerationStats:
    generation: int
    best_fitness: float
    average_fitness: float
    best_distance: float


class Evolution:
    def __init__(self, config: EvolutionConfig):
        self.config = config
        self.random = random.Random(config.seed)
        self.rng = np.random.default_rng(config.seed)
        self.population = [self._random_genome() for _ in range(config.population_size)]
        self.generation = 1
        self.history: list[GenerationStats] = []
        self.best_genome = self.population[0].copy()
        self.best_fitness = float("-inf")

    def _random_genome(self) -> np.ndarray:
        model = PolicyNetwork()
        for parameter in model.parameters():
            if parameter.ndim == 2:
                parameter.data.copy_(torch.as_tensor(self.rng.normal(0, 0.34, parameter.shape), dtype=parameter.dtype))
            else:
                parameter.data.copy_(torch.as_tensor(self.rng.normal(0, 0.10, parameter.shape), dtype=parameter.dtype))
        return flatten_parameters(model)

    def _select(self, ranked: list[tuple[float, np.ndarray]]) -> np.ndarray:
        candidates = self.random.sample(ranked, min(self.config.tournament_size, len(ranked)))
        return max(candidates, key=lambda item: item[0])[1]

    def evolve(self, fitness: list[float], distances: list[float]) -> GenerationStats:
        if len(fitness) != len(self.population):
            raise ValueError("Fitness count must match the population")
        ranked = sorted(zip(fitness, self.population), key=lambda item: item[0], reverse=True)
        best_score, current_best = ranked[0]
        stats = GenerationStats(
            self.generation,
            float(best_score),
            float(np.mean(fitness)),
            max(distances, default=0.0),
        )
        self.history.append(stats)
        if best_score > self.best_fitness:
            self.best_fitness = float(best_score)
            self.best_genome = current_best.copy()
        next_population = [genome.copy() for _, genome in ranked[: self.config.elite_count]]
        while len(next_population) < self.config.population_size:
            parent_a = self._select(ranked)
            parent_b = self._select(ranked)
            mask = self.rng.random(parent_a.size) < 0.5
            child = np.where(mask, parent_a, parent_b).astype(np.float32)
            mutation_mask = self.rng.random(child.size) < self.config.mutation_rate
            mutation_count = int(mutation_mask.sum())
            child[mutation_mask] += self.rng.normal(
                0,
                self.config.mutation_strength,
                mutation_count,
            ).astype(np.float32)
            next_population.append(child)
        self.population = next_population
        self.generation += 1
        return stats
