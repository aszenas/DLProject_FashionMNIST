"""Multilayer perceptron classifier for Fashion-MNIST."""

from collections.abc import Sequence

import torch
from torch import nn

DEFAULT_HIDDEN_SIZES = (256, 128)


class MLP(nn.Module):
    """Fully connected classifier with configurable hidden layers and dropout."""

    def __init__(
        self,
        hidden_sizes: Sequence[int] = DEFAULT_HIDDEN_SIZES,
        dropout: float = 0.0,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        if not hidden_sizes or any(size <= 0 for size in hidden_sizes):
            raise ValueError("Provide at least one positive hidden layer size.")
        if not 0 <= dropout < 1:
            raise ValueError("Dropout must be in the interval [0, 1).")

        layers = [nn.Flatten()]
        input_size = 28 * 28
        for hidden_size in hidden_sizes:
            layers.extend((nn.Linear(input_size, hidden_size), nn.ReLU(), nn.Dropout(dropout)))
            input_size = hidden_size
        layers.append(nn.Linear(input_size, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return raw class logits for [batch, 1, 28, 28] input."""
        return self.network(inputs)


def build_mlp(
    hidden_sizes: Sequence[int] = DEFAULT_HIDDEN_SIZES,
    dropout: float = 0.0,
    num_classes: int = 10,
) -> MLP:
    """Create a new MLP using the research baseline by default."""
    return MLP(hidden_sizes=hidden_sizes, dropout=dropout, num_classes=num_classes)
