"""Models: a linear predictor for LASSO and a multi-layer ReLU network."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

__all__ = ["LinearModel", "ReLUMLP"]


class LinearModel(nn.Module):
    """``X @ weight + bias``, with the bias held separate so it can go unpenalised."""

    def __init__(
        self,
        n_features: int,
        fit_intercept: bool = True,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        super().__init__()
        # Start at w = 0, right on the kink of the L1 penalty.
        self.weight = nn.Parameter(torch.zeros(n_features, dtype=dtype))
        self.bias = nn.Parameter(torch.zeros((), dtype=dtype)) if fit_intercept else None

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        out = X @ self.weight
        return out if self.bias is None else out + self.bias


class ReLUMLP(nn.Module):
    """Fully-connected ReLU network.

    ReLU has a kink at zero, so the training loss is not smooth.
    """

    def __init__(
        self,
        dims: Sequence[int] = (784, 128, 10),
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if len(dims) < 2:
            raise ValueError(f"need at least an input and output dim, got {dims}")

        layers: list[nn.Module] = []
        for i, (fan_in, fan_out) in enumerate(zip(dims[:-1], dims[1:], strict=True)):
            layers.append(nn.Linear(fan_in, fan_out, dtype=dtype))
            if i < len(dims) - 2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)
        self.dims = tuple(dims)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.net(X)
