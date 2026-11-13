"""Matched quality heads; material/probe metadata never enters forward()."""
import torch
from torch import nn


class QualityPredictor(nn.Module):
    def __init__(self, action_dim, method="image_only"):
        super().__init__()
        if method not in ("image_only", "probe_gru", "pooled_video"):
            raise ValueError("Unknown method")
        self.method = method
        self.image = nn.Sequential(nn.Linear(1920, 64), nn.LayerNorm(64), nn.GELU())
        self.pool = nn.Linear(1920, 8) if method == "pooled_video" else None
        self.hidden = nn.Sequential(nn.Linear(72 + action_dim, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU())
        self.output = nn.Linear(64, 1)

    def forward(self, image, action, material=None, probes=None):
        if self.method == "image_only":
            embedding = image.new_zeros((len(image), 8))
        elif self.method == "probe_gru":
            if material is None or material.shape != (len(image), 8):
                raise ValueError("Expected frozen material embeddings")
            embedding = material.detach()
        else:
            if probes is None or probes.shape != (len(image), 2, 32, 1920):
                raise ValueError("Expected two ordered RGB-feature clips")
            embedding = self.pool(probes.mean(dim=(1, 2)))
        return self.output(self.hidden(torch.cat((self.image(image), embedding, action), dim=1))).squeeze(-1)
