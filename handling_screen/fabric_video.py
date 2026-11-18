"""Grouped RGB readout smoke for the small real-fabric cohort."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from fabric_analysis import measure, D, spearman

torch.set_num_threads(2)


class Net(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.frame = nn.Sequential(
            nn.Linear(8 * 8 * 3, 24), nn.LayerNorm(24), nn.GELU()
        )
        self.gru = nn.GRU(24, 24, batch_first=True)
        self.out = nn.Linear(24, 3)

    def forward(self, x):
        frames = self.frame(x)
        if self.mode == "static":
            summary = frames[:, 0]
        elif self.mode == "pooled":
            summary = frames.mean(1)
        else:
            summary = self.gru(frames)[1][0]
        return self.out(summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    labels = np.load(args.cache / "labels.npy")
    x = []
    y = []
    for i in range(1, 31):
        w = np.load(args.cache / f"cloth{i:04d}_wind1.mp4.npy")
        strong = np.load(args.cache / f"cloth{i:04d}_wind3.mp4.npy")
        x.append(
            w.reshape(2, 48, 8, 16, 8, 16, 3).mean((3, 5)).reshape(2, 48, -1) / 128 - 1
        )
        y.append(
            [
                *np.log10(labels[labels[:, 0] == i, 1:].mean(0)),
                np.mean([measure(window)["envelope"] for window in strong]),
            ]
        )
    y = np.array(y)
    x = torch.FloatTensor(np.array(x))
    fold = np.random.default_rng(317).permutation(30) % 5
    report = {}
    for mode in ("static", "pooled", "ordered"):
        for seed in (31, 67):
            pred = np.empty_like(y)
            for split in range(5):
                tr = fold != split
                te = ~tr
                mu = np.nanmean(y[tr], 0)
                sd = np.maximum(0.01, np.nanstd(y[tr], 0))
                target = torch.FloatTensor(np.repeat((y[tr] - mu) / sd, 2, axis=0))
                valid = torch.isfinite(target)
                target = torch.nan_to_num(target)
                torch.manual_seed(seed)
                net = Net(mode)
                opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.02)
                src = x[tr].flatten(0, 1)
                for _ in range(90):
                    opt.zero_grad()
                    loss = (net(src) - target)[valid].square().mean()
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    pred[te] = (
                        net(x[te].flatten(0, 1)).reshape(-1, 2, 3).mean(1).numpy() * sd
                        + mu
                    )
            report[mode + str(seed)] = {}
            for j, label in enumerate(
                ("stiffness_log10", "area_weight_log10", "envelope_px")
            ):
                mask = np.isfinite(y[:, j])
                report[mode + str(seed)][label] = {
                    "mae": np.abs(pred[mask, j] - y[mask, j]).mean(),
                    "rho": spearman(pred[mask, j], y[mask, j]),
                }
    (D / "fabric-video.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
