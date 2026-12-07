"""Outcome predictors for rail draping that are goal-independent.

Each model predicts, for every candidate release, the far-side share the drape will settle
at and whether the cloth will stay on the rail. A release is then chosen for any goal.

  PickupNet  sees frames of the cloth being lifted and held, before the release is chosen
  StateNet   is told the bending stiffness and the start offset (privileged reference)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PickupNet(nn.Module):
    def __init__(self, frames, releases, size=96, width=32):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, stride=2, padding=1), nn.GroupNorm(8, cout), nn.SiLU())

        self.features = nn.Sequential(block(frames, width), block(width, width * 2),
                                      block(width * 2, width * 4), block(width * 4, width * 4), nn.Flatten())
        cells = (size // 16) ** 2
        self.head = nn.Sequential(nn.Linear(width * 4 * cells, 64), nn.SiLU(), nn.Linear(64, 2 * releases))

    def forward(self, clips):
        share, held = self.head(self.features(clips)).chunk(2, dim=1)
        return share, held


class StateNet(nn.Module):
    def __init__(self, releases, width=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, 2 * releases))

    def forward(self, state):
        share, held = self.net(state).chunk(2, dim=1)
        return share, held


def outcome_loss(share, held_logit, true_share, true_held):
    """Share error counts only where the cloth stayed on the rail; staying on is always scored."""
    share_error = ((share - true_share) ** 2 * true_held).sum() / true_held.sum().clamp(min=1)
    return share_error + F.binary_cross_entropy_with_logits(held_logit, true_held)


def choose_release(share, held_probability, reference_share, miss_penalty=1.0):
    """Index of the release with the lowest predicted miss for each row."""
    cost = (share - reference_share[:, None]).abs() + miss_penalty * (1 - held_probability)
    return cost.argmin(dim=1)
