import torch
import torch.nn as nn


class VoiceVibeNet(nn.Module):
    """Feed-forward MLP classifier for fixed-length MFCC audio features.

    Returns raw logits (no Softmax) for direct compatibility with nn.CrossEntropyLoss.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_classes: int,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        second_hidden = max(hidden_dim // 2, num_classes)
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, second_hidden),
            nn.BatchNorm1d(second_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(second_hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)
