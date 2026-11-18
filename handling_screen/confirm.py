"""Fit on development objects, then score actions on an independently generated bank."""

from evaluate import D, moments, predict
import numpy as np
import torch
from torch import nn
import json

torch.set_num_threads(2)


class VideoModel(nn.Module):
    def __init__(self, mode, actions):
        super().__init__()
        self.mode = mode
        self.frame = nn.Sequential(
            nn.Linear(3 * 16 * 16, 48), nn.LayerNorm(48), nn.GELU()
        )
        self.temporal = nn.GRU(48, 32, batch_first=True)
        self.head = nn.Linear(64 if mode in ("ordered", "shuffled") else 96, actions)

    def forward(self, x):
        b, p, t, c = x.shape
        f = self.frame(x).reshape(b * p, t, -1)
        if self.mode == "shuffled":
            order = torch.rand(f.shape[:2]).argsort(1)
            f = f.gather(1, order.unsqueeze(-1).expand_as(f))
        if self.mode in ("ordered", "shuffled"):
            _, h = self.temporal(f)
            features = h[0]
        else:
            features = f.mean(1) if self.mode == "pooled" else f[:, 0]
        return self.head(features.reshape(b, -1))


def pixels(c):
    # Average RGB over 4x4 tiles. Fixed color scaling, shared by all splits.
    n = len(c)
    return torch.tensor(
        c.reshape(n * 2, 2, 12, 16, 4, 16, 4, 3).mean((4, 6)).reshape(n * 2, 2, 12, -1)
        / 128
        - 1,
        dtype=torch.float32,
    )


def neural(train, test, y, actions, mode, seed):
    torch.manual_seed(seed)
    model = VideoModel(mode, actions)
    ys = torch.tensor(y.repeat(2, axis=0), dtype=torch.float32)
    center = ys.mean(0)
    scale = ys.std().clamp(min=0.001)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015)
    for _ in range(65):
        for batch in torch.randperm(len(train)).split(32):
            opt.zero_grad()
            loss = (model(train[batch]) - (ys[batch] - center) / scale).square().mean()
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        pred = model(test) * scale + center
    return pred.argmin(-1).numpy().reshape(-1, 2)


def run():
    dev = np.load(D / "runs.npz")
    fresh = np.load(D / "confirmation.npz")
    devclip = dev["clips"]
    freshclip = fresh["clips"]
    m = np.concatenate([moments(devclip), moments(freshclip)])
    a, b = pixels(devclip), pixels(freshclip)
    objs = np.concatenate([dev["objects"], fresh["objects"]])
    tr = np.arange(len(objs)) < len(devclip)
    te = ~tr
    result = {}
    for task in ("tray", "push", "guide40", "guide75"):
        key = "trays" if task == "tray" else "pushes"
        raw = np.concatenate([dev[key], fresh[key]])
        cost = (
            raw[..., 1] + 2 * (raw[..., 0] > 0.020)
            if task == "tray"
            else raw[..., 0] * 1000
        )
        if task.startswith("guide"):
            raw = np.concatenate(
                [
                    np.load(D / "runs-conveyor.npy"),
                    np.load(D / "confirmation-conveyor.npy"),
                ]
            )
            goal = 0.040 if task == "guide40" else 0.075
            cost = np.where(raw[..., 0] > 0, 1000 * abs(raw[..., 1] - goal), 200.0)
        mean = cost.mean(1)
        idx = np.where(te)[0]
        reps = np.arange(2)
        options = {}
        options["shared"] = np.full((te.sum(), 2), mean[tr].mean(0).argmin())
        options["shape"] = np.array(
            [[mean[tr & (objs[:, 0] == k)].mean(0).argmin()] * 2 for k in objs[te, 0]]
        )
        options["cross_repeat_oracle"] = cost[te, ::-1].argmin(-1)
        for name, f in [
            ("static", m[:, :, 0, 0]),
            ("pooled", m.mean(-2)),
            ("endpoints", m[:, :, :, [0, -1]]),
            ("nudge", m[:, :, 0]),
            ("pulse", m[:, :, 1]),
            ("both", m),
            ("extrema", np.concatenate([m.max(-2), m.min(-2)], -1)),
        ]:
            options[name] = predict(f, mean, tr, te, "mlp")
        for mode in ("static", "pooled", "ordered", "shuffled"):
            for seed in (31, 67):
                options[f"rgb_{mode}_{seed}"] = neural(
                    a, b, mean[tr], mean.shape[-1], mode, seed
                )
        result[task] = {}
        ref = cost[idx[:, None], reps, options["static"]]
        for name, pick in options.items():
            scores = cost[idx[:, None], reps, pick]
            gains = (ref - scores).reshape(-1, 4, 2).mean((1, 2))
            ci = np.percentile(
                np.random.default_rng(68).choice(gains, (5000, len(gains))).mean(1),
                [2.5, 97.5],
            )
            entry = {
                "cost": float(scores.mean()),
                "gain_CI_vs_static_moments": ci.tolist(),
                "shape_costs": [
                    float(scores[objs[te, 0] == k].mean()) for k in range(3)
                ],
            }
            if task == "tray":
                entry.update(
                    violation=float((raw[idx[:, None], reps, pick, 0] > 0.020).mean()),
                    duration=float(raw[idx[:, None], reps, pick, 1].mean()),
                )
            paired = {}
            for other in (
                "shape",
                "rgb_static_31",
                "rgb_pooled_31",
                "rgb_shuffled_31",
                "extrema",
            ):
                diff = (
                    (cost[idx[:, None], reps, options[other]] - scores)
                    .reshape(-1, 4, 2)
                    .mean((1, 2))
                )
                paired[other] = (
                    np.percentile(
                        np.random.default_rng(68)
                        .choice(diff, (5000, len(diff)))
                        .mean(1),
                        [2.5, 97.5],
                    )
                    .round(5)
                    .tolist()
                )
            entry["paired_gain_ci"] = paired
            if task.startswith("guide"):
                entry["exit_rate"] = float(raw[idx[:, None], reps, pick, 0].mean())
            result[task][name] = entry
        (D / "confirmation.json").write_text(json.dumps(result, indent=2) + "\n")
        print(task, "complete", flush=True)


if __name__ == "__main__":
    run()
