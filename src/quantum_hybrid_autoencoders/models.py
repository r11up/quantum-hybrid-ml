"""Reusable PyTorch model components for experiments."""

from __future__ import annotations


def require_torch():
    """Import torch lazily so lightweight project tests can run without it."""

    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise ImportError("Install the torch extra or requirements.txt to use model classes") from exc
    return torch, nn


class SimpleAutoencoder:
    """Factory for a compact fully connected autoencoder."""

    @staticmethod
    def build(input_dim: int, latent_dim: int = 8, hidden_dim: int = 32):
        torch, nn = require_torch()

        class _Autoencoder(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.encoder = nn.Sequential(
                    nn.Linear(input_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, latent_dim),
                )
                self.decoder = nn.Sequential(
                    nn.Linear(latent_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, input_dim),
                )

            def forward(self, x):
                z = self.encoder(x)
                return self.decoder(z), z

        return _Autoencoder()


def count_trainable_parameters(model) -> int:
    """Count trainable parameters for a torch model."""

    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
