"""PyTorch policy network and efficient batched population inference."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class PolicyNetwork(nn.Module):
    """7 sensor readings map to steering (-1..1) and throttle (0..1)."""

    layer_sizes = (7, 32, 32, 16, 2)

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(self.layer_sizes, self.layer_sizes[1:]))

    def forward(self, sensors: torch.Tensor) -> torch.Tensor:
        x = sensors
        for layer in self.layers[:-1]:
            x = F.relu(layer(x))
        x = self.layers[-1](x)
        return torch.stack((torch.tanh(x[..., 0]), torch.sigmoid(x[..., 1])), dim=-1)

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


def flatten_parameters(model: PolicyNetwork) -> np.ndarray:
    return np.concatenate([p.detach().cpu().numpy().reshape(-1) for p in model.parameters()]).astype(np.float32)


def parameter_shapes() -> list[tuple[int, ...]]:
    model = PolicyNetwork()
    return [tuple(p.shape) for p in model.parameters()]


def batched_actions(genomes: Sequence[np.ndarray], observations: np.ndarray) -> np.ndarray:
    """Run one independent PyTorch network per observation in a single batch."""
    params = [torch.as_tensor(np.stack([genome for genome in genomes]), dtype=torch.float32)[:, :]]
    flat = params[0]
    x = torch.as_tensor(observations, dtype=torch.float32).unsqueeze(-1)
    cursor = 0
    sizes = PolicyNetwork.layer_sizes
    for layer_index, (in_features, out_features) in enumerate(zip(sizes, sizes[1:])):
        weight_size = in_features * out_features
        weights = flat[:, cursor : cursor + weight_size].reshape(-1, out_features, in_features)
        cursor += weight_size
        biases = flat[:, cursor : cursor + out_features]
        cursor += out_features
        x = torch.bmm(weights, x).squeeze(-1) + biases
        if layer_index < 3:
            x = F.relu(x)
    output = torch.stack((torch.tanh(x[:, 0]), torch.sigmoid(x[:, 1])), dim=-1)
    return output.detach().cpu().numpy()


def load_genome(path: str) -> tuple[np.ndarray, dict]:
    data = torch.load(path, map_location="cpu", weights_only=False)
    if data.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint format")
    genome = np.asarray(data["genome"], dtype=np.float32)
    expected = PolicyNetwork().parameter_count
    if genome.size != expected:
        raise ValueError(f"Checkpoint has {genome.size} parameters; expected {expected}")
    return genome, {key: value for key, value in data.items() if key != "genome"}
