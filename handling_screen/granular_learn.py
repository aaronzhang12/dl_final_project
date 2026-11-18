"""Predict independent discharge trials from closed-gate probe clips."""

from pathlib import Path
import numpy as np
import torch
from torch import nn
from PIL import Image, ImageDraw
import json

D = Path(__file__).resolve().parent
torch.set_num_threads(2)


def features(film):
    # Visible blue grain masks, bed height and signed profile slopes per column.
    v = film.astype(np.int16)
    mask = v[..., 2] - v[..., 0] > 38
    ys = np.arange(96)[None, None, :, None]
    height = np.max((96 - ys) * mask, axis=2)
    profile = height[:, :, 10:86].reshape(2, 16, 19, 4).mean(-1)
    diff = np.mean(mask[:, 1:] != mask[:, :-1], (2, 3))
    return np.concatenate(
        [profile[:, 0].ravel(), np.array([mask[0, 0].sum() * 0.01])]
    ), np.r_[profile.mean(1).ravel(), profile.std(1).ravel(), diff.mean(1), diff.max(1)]


class Network(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.encoder = nn.Sequential(
            nn.Linear(24 * 24, 40), nn.LayerNorm(40), nn.GELU()
        )
        self.gru = nn.GRU(40, 40, batch_first=True)
        self.head = nn.Linear(80, 3)

    def forward(self, x):
        b = x.shape[0]
        f = self.encoder(x).reshape(2 * b, 16, 40)
        if self.mode == "static":
            h = f[:, 0]
        elif self.mode == "pooled":
            h = f.mean(1)
        else:
            h = self.gru(f)[1][0]
        return self.head(h.reshape(b, -1)).sigmoid()


def shrink(x):
    # Blue-red camera contrast, spatial averaging after color conversion.
    mask = x[..., 2].astype(np.int16) - x[..., 0]
    return torch.FloatTensor(
        mask.reshape(len(x), 2, 16, 24, 4, 24, 4)
        .mean((4, 6))
        .reshape(len(x), 2, 16, -1)
        / 128.0
    )


def neural(x, y, n, mode, seed):
    torch.manual_seed(seed)
    net = Network(mode)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015)
    target = torch.FloatTensor(y[:n])
    for _ in range(100):
        for j in torch.randperm(n).split(32):
            opt.zero_grad()
            loss = (net(x[j]) - target[j]).square().mean()
            loss.backward()
            opt.step()
    with torch.no_grad():
        return net(x[n:]).numpy()


def ridge(f, y, n):
    mean = f[:n].mean(0)
    sd = np.maximum(0.05, f[:n].std(0))
    x = (f - mean) / sd
    coef = np.linalg.solve(
        x[:n].T @ x[:n] + 12 * np.eye(x.shape[1]), x[:n].T @ (y[:n] - y[:n].mean(0))
    )
    return np.clip(y[:n].mean(0) + x[n:] @ coef, 0, 1)


def main():
    a = np.load(D / "granular.npz")
    b = np.load(D / "granular-fresh.npz")
    n = len(a["materials"])
    y = np.concatenate([a["labels"], b["labels"]]).mean(1)
    mats = np.concatenate([a["materials"], b["materials"]])
    family = np.eye(4)[mats[:, 0].astype(int)]
    films = np.concatenate([a["films"], b["films"]])
    f = [features(v) for v in films]
    x = shrink(films)
    preds = {
        "shared": np.tile(y[:n].mean(0), (len(x) - n, 1)),
        "exact_geometry": ridge(np.c_[family, mats[:, 1:4]], y, n),
        "hidden_parameters": ridge(np.c_[family, mats[:, 1:]], y, n),
        "static_bed": ridge(np.stack([r[0] for r in f]), y, n),
        "bed_motion": ridge(np.stack([r[1] for r in f]), y, n),
    }
    for mode in ("static", "pooled", "ordered", "shuffled", "tap", "rock"):
        for seed in (31, 67):
            ins = x
            if mode in ("tap", "rock"):
                ins = x[:, [0, 0] if mode == "tap" else [1, 1]]
            if mode == "shuffled":
                order = (
                    torch.tensor(
                        np.random.default_rng(312).random(x.shape[:3]).argsort(2)
                    )
                    .unsqueeze(-1)
                    .expand_as(x)
                )
                ins = x.gather(2, order)
            preds[mode + str(seed)] = neural(ins, y, n, mode, seed)
    target = y[n:]
    scores = {}
    for name, pred in preds.items():
        ae = abs(pred - target)
        diff = (abs(preds["static31"] - target) - ae).reshape(-1, 4, 3).mean((1, 2))
        scores[name] = {
            "mae_fraction": ae.mean(),
            "per_aperture": ae.mean(0).tolist(),
            "gain_ci_vs_static31": np.percentile(
                np.random.default_rng(5).choice(diff, (5000, len(diff))).mean(1),
                [2.5, 97.5],
            ).tolist(),
        }
    labels = b["labels"]

    # One prior test at each aperture and a future, independently initialized packing.
    # Width classes include "none of the three met the throughput target".
    def width(v):
        ok = v >= 0.80
        return np.where(ok.any(-1), ok.argmax(-1), 3)

    decision = {}
    for name in (
        "shared",
        "static31",
        "pooled31",
        "rock31",
        "ordered31",
        "ordered67",
        "one_discharge_per_width",
        "opposite_friction",
    ):
        errors = []
        correct = []
        optimistic = []
        for rep in range(4):
            future = labels[:, rep]
            if name == "one_discharge_per_width":
                pred = labels[:, (rep + 1) % 4]
            elif name == "opposite_friction":
                pred = preds["ordered31"][np.arange(len(target)) ^ 3]
            else:
                pred = preds[name]
            errors.append(abs(pred - future).mean())
            correct.append((width(pred) == width(future)).mean())
            optimistic.append((width(pred) < width(future)).mean())
        decision[name] = {
            "single_trial_mae": np.mean(errors),
            "narrowest_adequate_exact": np.mean(correct),
            "selected_too_narrow": np.mean(optimistic),
        }
    result = {
        "n_source": n,
        "n_fresh": len(target),
        "fresh_mean_discharge": labels.mean((0, 1)).tolist(),
        "repeat_half_correlations": [
            np.corrcoef(labels[:, :2, i].mean(1), labels[:, 2:, i].mean(1))[0, 1]
            for i in range(3)
        ],
        "scores": scores,
        "query_decisions": decision,
    }
    (D / "granular.json").write_text(json.dumps(result, indent=2) + "\n")
    pic = Image.new("RGB", (6 * 96, 4 * 120), "white")
    for row, j in enumerate((0, 4, 8, 12)):
        ImageDraw.Draw(pic).text(
            (2, row * 120 + 2),
            ["Round", "Four-sided", "Six-sided", "Triangular"][row]
            + " grains under oscillation",
            fill="black",
        )
        for t, i in enumerate((0, 3, 6, 9, 12, 15)):
            pic.paste(Image.fromarray(b["films"][j, 1, i]), (t * 96, row * 120 + 18))
    pic.save(D / "grain-probes.png")


if __name__ == "__main__":
    main()
