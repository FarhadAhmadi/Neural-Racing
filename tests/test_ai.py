import numpy as np
import torch

from neural_racing.ai.evolution import Evolution
from neural_racing.ai.network import PolicyNetwork, batched_actions, flatten_parameters
from neural_racing.config import EvolutionConfig


def test_network_has_expected_input_and_output_dimensions():
    model = PolicyNetwork()
    result = model(torch.zeros(4, 7))
    assert result.shape == (4, 2)
    assert torch.all(result[:, 0] >= -1) and torch.all(result[:, 0] <= 1)
    assert torch.all(result[:, 1] >= 0) and torch.all(result[:, 1] <= 1)


def test_batched_genome_inference_matches_single_model():
    model = PolicyNetwork()
    genome = flatten_parameters(model)
    observations = np.linspace(0, 1, 14, dtype=np.float32).reshape(2, 7)
    expected = model(torch.from_numpy(observations)).detach().numpy()
    actual = batched_actions([genome, genome], observations)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)


def test_evolution_preserves_elite_and_generates_population():
    evolution = Evolution(EvolutionConfig(population_size=8, elite_count=2, tournament_size=3, seed=42))
    elite = evolution.population[7].copy()
    scores = [float(i) for i in range(8)]
    stats = evolution.evolve(scores, list(range(8)))
    assert stats.best_fitness == 7
    assert len(evolution.population) == 8
    assert any(np.array_equal(genome, elite) for genome in evolution.population[:2])
    assert evolution.generation == 2


def test_mutation_and_random_seed_are_reproducible():
    cfg = EvolutionConfig(population_size=6, elite_count=1, seed=123)
    first, second = Evolution(cfg), Evolution(cfg)
    for a, b in zip(first.population, second.population):
        np.testing.assert_array_equal(a, b)
    first.evolve([0, 1, 2, 3, 4, 5], [0] * 6)
    second.evolve([0, 1, 2, 3, 4, 5], [0] * 6)
    for a, b in zip(first.population, second.population):
        np.testing.assert_array_equal(a, b)


def test_crossover_combines_parent_parameters_without_mutation():
    config = EvolutionConfig(
        population_size=5,
        elite_count=1,
        tournament_size=1,
        mutation_rate=0,
        seed=77,
    )
    evolution = Evolution(config)
    parents = [genome.copy() for genome in evolution.population]
    evolution.evolve([0, 1, 2, 3, 4], [0] * 5)
    children = evolution.population[1:]
    assert any(not any(np.array_equal(child, parent) for parent in parents) for child in children)
    for child in children:
        # Uniform crossover can only copy a gene from either parent when mutation is disabled.
        parent_genes = np.stack(parents)
        assert np.all(np.any(child[:, None] == parent_genes.T, axis=1))


def test_mutation_changes_non_elite_genomes():
    config = EvolutionConfig(
        population_size=4,
        elite_count=1,
        tournament_size=2,
        mutation_rate=1,
        mutation_strength=0.2,
        seed=91,
    )
    evolution = Evolution(config)
    original = [genome.copy() for genome in evolution.population]
    evolution.evolve([0, 1, 2, 3], [0] * 4)
    assert all(not any(np.array_equal(child, parent) for parent in original) for child in evolution.population[1:])
