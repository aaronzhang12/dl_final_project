"""Grouped cross-validation. Both probe repeats stay with their object."""

from pathlib import Path
import numpy as np
import torch
from torch import nn
from PIL import Image, ImageDraw
import json

D = Path(__file__).resolve().parent
torch.set_num_threads(1)


def moments(clips):
    pix = clips.astype(np.int16)
    mask = (pix[..., 2] - pix[..., 0] > 25) & (pix[..., 2] - pix[..., 1] > 15)
    yy, xx = np.mgrid[:64, :64]
    n = mask.sum((-2, -1))
    if n.min() < 5:
        raise ValueError("insufficient object pixels")
    mx = (mask * xx).sum((-2, -1)) / n
    my = (mask * yy).sum((-2, -1)) / n
    dx = xx - mx[..., None, None]
    dy = yy - my[..., None, None]
    return np.stack(
        [
            mx,
            my,
            n**0.5,
            (mask * dx**2).sum((-2, -1)) / n,
            (mask * dy**2).sum((-2, -1)) / n,
            (mask * dy * dx).sum((-2, -1)) / n,
        ],
        axis=-1,
    )


def predict(f, y, tr, te, model):
    # Source query labels averaged over independent perturbations.
    x = f.reshape(len(f), 2, -1)
    a = x[tr].reshape(-1, x.shape[-1])
    b = x[te].reshape(-1, x.shape[-1])
    scale = np.maximum(a.std(0), 0.08)
    mean = a.mean(0)
    a = (a - mean) / scale
    b = (b - mean) / scale
    target = np.repeat(y[tr], 2, axis=0)
    if model == "neighbor":
        dist = ((b[:, None] - a[None]) ** 2).mean(-1)
        pred = target[np.argsort(dist, axis=1)[:, :5]].mean(1)
    else:
        torch.manual_seed(31)
        net = nn.Sequential(
            nn.Linear(a.shape[1], 48), nn.ReLU(), nn.Linear(48, y.shape[1])
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.02)
        tscale = max(0.001, target.std())
        center = target.mean(0)
        xt = torch.FloatTensor(a)
        yt = torch.FloatTensor((target - center) / tscale)
        for _ in range(120):
            opt.zero_grad()
            loss = (net(xt) - yt).square().mean()
            loss.backward()
            opt.step()
        pred = net(torch.FloatTensor(b)).detach().numpy() * tscale + center
    return pred.reshape(-1, 2, y.shape[1]).argmin(-1)


def main():
    data = np.load(D / "runs.npz")
    objs = data["objects"]
    groups = np.arange(len(objs)) // 4
    clips = data["clips"]
    m = moments(clips)
    summary = {"objects": len(objs), "groups": len(set(groups)), "results": {}}
    sample = Image.new("RGB", (6 * 96, 6 * 96 + 18), "white")
    for g in range(3):
        for p in range(2):
            for j, t in enumerate([0, 2, 4, 6, 8, 11]):
                sample.paste(
                    Image.fromarray(clips[g * 4, 0, p, t]).resize((96, 96)),
                    (j * 96, (g * 2 + p) * 96 + 18),
                )
    ImageDraw.Draw(sample).text(
        (4, 2),
        "Successive frames: box, cylinder, sphere. Each pair: nudge then tray pulse.",
        fill="black",
    )
    sample.save(D / "probe-frames.png")
    for task in ["tray", "push"]:
        raw = data["trays"] if task == "tray" else data["pushes"]
        y = (
            raw[..., 1] + (raw[..., 0] > 0.020) * 2
            if task == "tray"
            else raw[..., 0] * 1000
        )
        feat = {
            "static": m[:, :, 0, 0],
            "pooled": m.mean(-2),
            "nudge": m[:, :, 0],
            "pulse": m[:, :, 1],
            "both": m,
            "endpoints": m[:, :, :, [0, -1]],
            "extrema": np.concatenate([m.min(-2), m.max(-2)], -1),
        }
        costs = {
            name: np.zeros(len(m))
            for name in ["shared", "geometry", "repeat_oracle", *feat, "neighbor"]
        }
        selected = {k: [] for k in costs}
        for k in range(4):
            tr = groups % 4 != k
            te = ~tr
            mean = y.mean(1)
            idx = np.where(te)[0]
            for name in costs:
                if name == "repeat_oracle":
                    picks = y[te, ::-1].argmin(-1)
                elif name == "shared":
                    picks = np.full((sum(te), 2), mean[tr].mean(0).argmin())
                elif name == "geometry":
                    picks = np.array(
                        [
                            [mean[tr & (objs[:, 0] == kind)].mean(0).argmin()] * 2
                            for kind in objs[te, 0]
                        ]
                    )
                else:
                    picks = predict(
                        feat.get(name, m),
                        mean,
                        tr,
                        te,
                        "neighbor" if name == "neighbor" else "mlp",
                    )
                actual = y[idx[:, None], np.arange(2), picks]
                costs[name][te] = actual.mean(1)
                selected[name].append(picks)
        base = costs["static"]
        out = {}
        for name, vals in costs.items():
            gain = (base - vals).reshape(-1, 4).mean(1)
            rng = np.random.default_rng(987)
            ci = np.percentile(rng.choice(gain, (5000, len(gain))).mean(1), [2.5, 97.5])
            out[name] = {
                "cost": round(vals.mean(), 4),
                "gain_vs_static_ci": ci.round(4).tolist(),
                "by_shape": [round(vals[objs[:, 0] == i].mean(), 4) for i in range(3)],
            }
        summary["results"][task] = out
    (D / "scores.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
