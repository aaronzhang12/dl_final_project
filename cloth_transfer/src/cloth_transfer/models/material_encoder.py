"""RGB-feature-only temporal encoder and an eight-dimensional VICReg objective."""

import torch
from torch import nn
from torch.nn import functional as functional


class MaterialEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(1920, 64), nn.LayerNorm(64), nn.GELU())
        self.gru = nn.GRU(64, 64, batch_first=True)
        self.output = nn.Linear(64, 8)

    def forward(self, features):
        if features.ndim != 3 or tuple(features.shape[1:]) != (32, 1920):
            raise ValueError("Expected ordered RGB features [batch, 32, 1920].")
        sequence, hidden = self.gru(self.projection(features))
        return self.output(hidden[-1])


def vicreg(first, second):
    if first.shape != second.shape or first.ndim != 2 or first.shape[1] != 8 or first.shape[0] < 2:
        raise ValueError("VICReg needs paired [batch >= 2, 8] embeddings.")
    agreement = functional.mse_loss(first, second)
    deviations = [torch.sqrt(values.var(dim=0, unbiased=True) + 1e-4) for values in (first, second)]
    variance = sum(functional.relu(1 - values).mean() for values in deviations) / 2
    covariance = first.new_zeros(())
    for values in (first, second):
        centered = values - values.mean(dim=0)
        matrix = centered.T @ centered / (len(values) - 1)
        off_diagonal = matrix - torch.diag_embed(torch.diagonal(matrix))
        covariance = covariance + off_diagonal.square().sum() / values.shape[1]
    loss = 25 * agreement + 25 * variance + covariance
    return loss, {"agreement": agreement.detach(), "variance_penalty": variance.detach(),
                  "covariance_penalty": covariance.detach(),
                  "minimum_std": torch.stack(deviations).min().detach()}
