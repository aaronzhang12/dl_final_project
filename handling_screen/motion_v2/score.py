"""Choose among recorded executions, with the same candidates and goals for every selector."""

import sys
import json
from pathlib import Path
from itertools import combinations
import numpy as np
import torch
from torch import nn

D = Path(__file__).resolve().parent
torch.set_num_threads(2)


def losses(task, d):
    if task in ("parking", "coast"):
        pose = d["poses"]
        obj = d["objects"]
        out = []
        positions = []
        for side in (-1, 1):
            xy = np.linalg.norm(pose[..., :2] - [0.105, side * 0.015], axis=-1) * 1000
            yaw = pose[..., 2] - side * np.deg2rad(20)
            # Rectangle is invariant to half turns. Cylinders and balls have no yaw target.
            yaw = np.where(
                obj[:, 0, None, None] == 0, 0.5 * np.angle(np.exp(2j * yaw)), yaw
            )
            penalty = (
                2000
                * obj[:, 1, None, None]
                * abs(np.sin(yaw / 2))
                * np.isin(obj[:, 0], [0, 3, 4])[:, None, None]
            )
            out.append(np.hypot(xy, penalty))
            positions.append(xy)
        return np.stack(out, 2), {"position_mm": np.stack(positions, 2)}
    if task == "scoop":
        a = 100 * (1 - d["out"][:, :, None, :])
        return a, {"at_least_90pct": a <= 10}
    a = d["out"]
    if task in ("upright", "laydown", "two-stage"):
        obj = d["objects"]
        dx = abs(a[..., 0] - 120)
        target_angle = np.pi / 2 if task in ("laydown", "two-stage") else 0
        angle_error = abs(a[..., 1] - target_angle)
        orientation = np.hypot(obj[:, 0], obj[:, 1])[:, None, None] * np.sin(
            angle_error / 2
        )
        return np.hypot(dx, orientation)[:, :, None], {
            "position_mm": dx[:, :, None],
            "tipped": (a[..., 1] > np.pi / 4)[:, :, None],
            "within_pose": ((dx <= 20) & (angle_error <= np.deg2rad(20)))[:, :, None],
        }
    y = np.stack([100 * abs(a - goal) for goal in (0.40, 0.70)], 2)
    return y, {"within_10pp": y <= 10}


class Model(nn.Module):
    def __init__(self, mode, p, k):
        super().__init__()
        self.mode = mode
        self.frame = nn.Sequential(
            nn.Linear(16 * 16 * 3, 48), nn.LayerNorm(48), nn.GELU()
        )
        self.gru = nn.GRU(48, 48, batch_first=True)
        self.head = nn.Sequential(nn.Linear(p * 48, 64), nn.GELU(), nn.Linear(64, k))

    def forward(self, x):
        b, p, t, _ = x.shape
        f = self.frame(x).reshape(b * p, t, 48)
        if self.mode == "static":
            v = f[:, 0]
        elif self.mode == "pooled":
            v = f.mean(1)
        else:
            if self.mode == "shuffled":
                order = torch.rand(f.shape[:2]).argsort(1)
                f = f.gather(1, order[:, :, None].expand_as(f))
            v = self.gru(f)[1][0]
        return self.head(v.reshape(b, -1))


def train(x, y, n, mode, seed):
    torch.manual_seed(seed)
    shape = y.shape[1:]
    net = Model(mode, x.shape[1], int(np.prod(shape)))
    target = torch.tensor(y[:n].reshape(n, -1), dtype=torch.float32)
    mu = target.mean(0)
    sd = target.std(0).clamp_min(1.0)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015)
    for _ in range(90):
        for j in torch.randperm(n).split(32):
            opt.zero_grad()
            loss = (net(x[j]) - (target[j] - mu) / sd).square().mean()
            loss.backward()
            opt.step()
    with torch.no_grad():
        return (net(x[n:]) * sd + mu).numpy().reshape((-1, *shape)).argmin(-1)


def pixels(c):
    n, p, t, h, w, _ = c.shape
    return torch.FloatTensor(
        c.reshape(n, p, t, 16, h // 16, 16, w // 16, 3)
        .mean((4, 6))
        .reshape(n, p, t, -1)
        / 128
        - 1
    )


def score(task):
    bank = "upright" if task == "laydown" else task
    data = (
        {"clips": np.load(D / "feeder.npz")["clips"], "out": np.load(D / "scoop.npy")}
        if task == "scoop"
        else np.load(D / f"{bank}.npz")
    )
    n = {
        "coast": 160,
        "scoop": 144,
        "two-stage": 160,
        "laydown": 160,
        "upright": 160,
        "parking": 180,
        "feeder": 144,
    }[task]
    costs, diagnostics = losses(task, data)
    raw = data["clips"]
    x = pixels(raw)
    all_y = costs.mean(1)
    test = costs[n:]
    nt, nr, ng, _ = test.shape
    shared = all_y[:n].mean(0).argmin(-1)
    picks = {"shared": np.tile(shared, (nt, 1))}
    if task not in ("feeder", "scoop"):
        obj = data["objects"]
        visible = (
            np.c_[np.eye(5)[obj[:, 0].astype(int)], obj[:, 1:4]]
            if task in ("parking", "coast")
            else obj[:, :2]
        )
        scaled = visible / np.maximum(visible[:n].std(0), 1e-5)
        nn_idx = np.argsort(((scaled[n:, None] - scaled[None, :n]) ** 2).sum(-1))[
            :, :12
        ]
        picks["geometry"] = all_y[nn_idx].mean(1).argmin(-1)
    names = (
        ["tap", "rock", "rake"] if task in ("feeder", "scoop") else ["nudge", "pulse"]
    )
    for seed in (31, 67):
        for mode in ["static", "pooled", "ordered", "shuffled"]:
            picks[f"{mode}{seed}"] = train(x, all_y, n, mode, seed)
        for count in range(1, len(names)):
            for subset in combinations(range(len(names)), count):
                picks["+".join(names[i] for i in subset) + str(seed)] = train(
                    x[:, list(subset)], all_y, n, "ordered", seed
                )
        for mask in (1, 2, 3):
            picks[f"swap{mask}_{seed}"] = picks[f"ordered{seed}"][np.arange(nt) ^ mask]
    fixed = {k: np.repeat(v[:, None, :], nr, axis=1) for k, v in picks.items()}
    fixed["other_repeat"] = np.stack(
        [np.delete(test, r, axis=1).mean(1).argmin(-1) for r in range(nr)], axis=1
    )

    def take(table, idx):
        return np.take_along_axis(table, idx[..., None], -1)[..., 0]

    out = {}
    for k, idx in fixed.items():
        actual = take(test, idx)
        delta = (
            (take(test, fixed["static31"]) - actual)
            .reshape(nt // 4, 4, nr, ng)
            .mean((1, 2, 3))
        )
        out[k] = {
            "cost": float(actual.mean()),
            "goals": actual.mean((0, 1)).tolist(),
            "gain_ci_vs_static31": np.percentile(
                np.random.default_rng(417).choice(delta, (4000, len(delta))).mean(1),
                [2.5, 97.5],
            ).tolist(),
        }
        for metric, values in diagnostics.items():
            out[k][metric] = float(take(values[n:], idx).mean())
        if task in ("parking", "coast"):
            out[k]["by_family"] = [
                float(actual[data["objects"][n:, 0] == i].mean()) for i in range(5)
            ]
    np.savez_compressed(D / f"{task}-choices.npz", **picks)
    (D / f"{task}.json").write_text(json.dumps(out, indent=2) + "\n")
    print(task, flush=True)


if __name__ == "__main__":
    score(sys.argv[1])
