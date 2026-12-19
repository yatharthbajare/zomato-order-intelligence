"""PyTorch model definition for the Stage 3 neural challenger (importable so the checkpoint can be reloaded)."""
import torch
from torch import nn


class CancelMLP(nn.Module):
    """input -> 64 -> 32 -> 1 logit; BatchNorm before ReLU on both hidden layers, none on the output."""

    def __init__(self, n_in: int):
        super().__init__()
        self.fc1 = nn.Linear(n_in, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.out = nn.Linear(32, 1)
        self.act = nn.ReLU()
        for layer in (self.fc1, self.fc2, self.out):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.bn1(self.fc1(x)))
        x = self.act(self.bn2(self.fc2(x)))
        return self.out(x)


def mlp_param_formula(n_in: int) -> int:
    """Linear layers: inputs*outputs + biases; batch norm: scale + shift per unit."""
    linear = (n_in * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1)
    batchnorm = 2 * 64 + 2 * 32
    return linear + batchnorm
