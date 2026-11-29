"""Versioned best-policy persistence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def save_checkpoint(
    path: str | Path,
    genome: np.ndarray,
    generation: int,
    fitness: float,
    track: str,
    seed: int,
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": 1,
            "genome": np.asarray(genome, dtype=np.float32),
            "generation": generation,
            "fitness": fitness,
            "track": track,
            "seed": seed,
        },
        destination,
    )
