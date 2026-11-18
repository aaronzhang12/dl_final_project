"""Predict independent physical executions and rank the same menu for every method."""

import argparse
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from collect import BANK
from sim import D, GOALS, wrap

torch.set_num_threads(2)


def features(bank):
    clips = bank["clips"]
    frame = torch.from_numpy(clips.reshape(-1, *clips.shape[-3:])).permute(0, 3, 1, 2)
    pooled = torch.cat(
        [F.adaptive_avg_pool2d(x.float() / 255, (20, 30)) for x in frame.split(128)]
    )
    img = (pooled - torch.tensor([232, 228, 217])[None, :, None, None] / 255).reshape(
        *clips.shape[:3], -1
    )
    # Simple visual pose surrogate: center, second moments and heading marker.
    tracks = []
    for batch in np.array_split(clips, 16):
        r, g, b = np.moveaxis(batch.astype(float), -1, 0)
        mask = (g - r > 20) & (b - r > 20)
        marker = (r - b > 55) & (g - b > 45) & (g > 120)
        y, x = np.indices(mask.shape[-2:])

        def mean(im, field):
            return (im * field).sum((-2, -1)) / np.maximum(1, im.sum((-2, -1)))

        cx, cy = mean(mask, x), mean(mask, y)
        tracks.append(
            np.stack(
                [
                    cx,
                    cy,
                    mean(marker, x) - cx,
                    mean(marker, y) - cy,
                    np.sqrt(np.maximum(0, mean(mask, x * x) - cx * cx)),
                    np.sqrt(np.maximum(0, mean(mask, y * y) - cy * cy)),
                ],
                -1,
            )
        )
    tr = np.concatenate(tracks)
    metrics = np.concatenate(
        [tr[:, :, 0], tr[:, :, -1], tr.mean(2), tr.std(2), tr[:, :, -1] - tr[:, :, -3]],
        -1,
    )
    return img, torch.FloatTensor(metrics.reshape(len(clips), -1))


class Model(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.enc = nn.Sequential(nn.Linear(1800, 40), nn.LayerNorm(40), nn.GELU())
        self.gru = nn.GRU(40, 40, batch_first=True)
        d = {
            "tracked": 60,
            "distance": 2,
            "endpoints": 160,
            "brief": 40,
            "brisk": 40,
        }.get(mode, 80)
        self.embed = nn.Sequential(nn.Linear(d, 40), nn.GELU(), nn.Linear(40, 8))
        self.head = nn.Sequential(
            nn.Linear(12, 96), nn.GELU(), nn.Linear(96, 96), nn.GELU(), nn.Linear(96, 5)
        )

    def encode(self, x):
        if self.mode in ("tracked", "distance"):
            return self.embed(x)
        if self.mode in ("brief", "brisk"):
            x = x[:, [0 if self.mode == "brief" else 1]]
        n, p, t, _ = x.shape
        if self.mode == "static":
            x = x[:, :, :1]
        if self.mode == "endpoints":
            x = x[:, :, [0, -1]]
        z = self.enc(x).reshape(n * p, -1, 40)
        if self.mode in ("ordered", "shuffled"):
            if self.mode == "shuffled":
                perm = torch.rand(z.shape[:2]).argsort(1)
                z = z.gather(1, perm[:, :, None].expand_as(z))
            z = self.gru(z)[1][0]
        elif self.mode != "endpoints":
            z = z.mean(1)
        return self.embed(z.reshape(n, -1))

    def predict(self, z, act):
        inputs = torch.cat(
            [z[:, None].expand(-1, len(act), -1), act[None].expand(len(z), -1, -1)], -1
        )
        return self.head(inputs)


def encode_actions(a):
    return torch.FloatTensor((a - [0, 0, 0.15, 0.38]) / [0.5, 0.25, 0.04, 0.16])


def decode_prediction(raw):
    return np.stack(
        [
            0.15 + raw[..., 0] / 6,
            raw[..., 1] / 8,
            np.arctan2(raw[..., 3], raw[..., 2]),
            1 / (1 + np.exp(-np.clip(raw[..., 4], -30, 30))),
        ],
        axis=-1,
    )


def cost(p):
    # p has shape (..., actions, [x,y,yaw,p(rail),...]).
    delta = p[..., None, :, :2] - GOALS[:, None, :2]
    xy = np.linalg.norm(delta, axis=-1)
    ang = abs(wrap(p[..., None, :, 2] - GOALS[:, None, 2]))
    return 1000 * xy + 50 * ang + 40 * p[..., None, :, 3], xy, ang


def evaluate(p, choice):
    err, xy, ang = cost(p)
    pick = choice[:, None, :, None]

    def select(x):
        return np.take_along_axis(x, pick, -1)[..., 0]

    rail = select(np.broadcast_to(p[:, :, None, :, 3], err.shape))
    return np.stack(
        [
            select(err),
            (select(xy) <= 0.020) & (select(ang) <= np.deg2rad(15)) & (rail == 0),
            select(xy) * 1000,
            rail,
        ],
        -1,
    ).mean((1, 2))


def linear_probe(z, ze, labels, truth):
    scale = np.maximum(z.std(0), 1e-4)

    def design(a):
        return np.column_stack([(a - z.mean(0)) / scale, np.ones(len(a))])

    x = design(z)
    beta = np.linalg.solve(
        x.T @ x + 0.5 * np.eye(x.shape[1]), x.T @ (2 * labels.astype(float) - 1)
    )
    return ((design(ze) @ beta > 0) == truth).mean(0).tolist()


def summary(values, ids):
    return {
        key: v.mean(0).tolist()
        for key, v in [
            ("all", values),
            ("new_objects", values[ids % 4 != 3]),
            ("held_combo", values[ids % 4 == 3]),
        ]
    }


def run(kind, ablate=False):
    s = np.load(BANK / f"{kind}-source.npz")
    e = np.load(BANK / f"{kind}-transfer.npz")
    img, tr = features(s)
    test, te = features(e)

    def distance(v):
        # Two external centroid displacements in pixels, one per probe.
        v = v.reshape(-1, 2, 30)
        return torch.linalg.vector_norm(v[:, :, 6:8] - v[:, :, :2], dim=-1)

    ds, de = distance(tr), distance(te)
    dm, dstd = ds.mean(0), ds.std(0).clamp(min=0.03)
    ds, de = (ds - dm) / dstd, (de - dm) / dstd
    center, scale = tr.mean(0), tr.std(0).clamp(min=0.03)
    tr, te = (tr - center) / scale, (te - center) / scale

    def labels(ids):
        return np.column_stack([ids % 4 >= 2, ids % 2 == 1])

    ids = e["ids"]
    p = e["poses"]
    act, qa = encode_actions(s["actions"]), encode_actions(e["actions"])
    sp = s["poses"]
    y = torch.FloatTensor(
        np.stack(
            [
                (sp[..., 0] - 0.15) * 6,
                sp[..., 1] * 8,
                np.cos(sp[..., 2]),
                np.sin(sp[..., 2]),
                sp[..., 3],
            ],
            -1,
        ).mean(1)
    )
    result = {
        "metrics": [
            "pose_cost_mm",
            "success_fraction",
            "position_error_mm",
            "rail_fraction",
        ],
        "selectors": {},
        "readouts": {},
        "paired_95": {},
    }
    vals = {}
    choices = {}
    rows = np.arange(len(ids))
    # Select using empirical source-mean costs, interpolated onto the new action menu.
    dist = torch.cdist(qa, act).numpy()
    weights = np.exp(-(dist**2) / (2 * 0.65**2))
    mean = cost(sp)[0].mean((0, 1))
    fixed = (mean @ (weights / weights.sum(1, keepdims=True)).T).argmin(-1)
    vals["shared"] = evaluate(p, np.tile(fixed, (len(p), 1)))
    modes = (
        ["brief", "brisk", "distance"]
        if ablate
        else ["static", "pooled", "ordered", "shuffled", "endpoints", "tracked"]
    )
    for mode in modes:
        for seed in (31, 67):
            torch.manual_seed(seed)
            model = Model(mode)
            opt = torch.optim.AdamW(model.parameters(), lr=0.001)
            train, obs = (tr, te) if mode == "tracked" else (img, test)
            if mode == "distance":
                train, obs = ds, de
            for epoch in range(100):
                for j in torch.randperm(len(train)).split(36):
                    z = model.encode(train[j])
                    pred = model.predict(z, act)
                    loss = F.smooth_l1_loss(
                        pred[:, :, :4], y[j, :, :4], beta=0.16
                    ) + 0.22 * F.binary_cross_entropy_with_logits(
                        pred[:, :, 4], y[j, :, 4]
                    )
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            key = f"{mode}-{seed}"
            if mode in ("static", "pooled", "ordered"):
                torch.save(model.state_dict(), BANK / f"{kind}-{key}.pt")
            with torch.no_grad():
                z = model.encode(train)
                ze = model.encode(obs)
                result["readouts"][key] = linear_probe(
                    z.numpy(), ze.numpy(), labels(s["ids"]), labels(ids)
                )
                for name, index in [
                    ("own", rows),
                    ("swap_material", rows ^ 2),
                    ("swap_ballast", rows ^ 1),
                ]:
                    est = model.predict(ze[index], qa).numpy()
                    pred = decode_prediction(est)
                    idx = cost(pred)[0].argmin(-1)
                    tag = key if name == "own" else key + "-" + name
                    vals[tag] = evaluate(p, idx)
                    if name == "own":
                        choices[key] = idx
            print(kind, key, flush=True)
    if ablate:
        result["selectors"] = {k: summary(v, ids) for k, v in vals.items()}
        (D / f"{kind}-probes.json").write_text(json.dumps(result, indent=2) + "\n")
        return
    costs = cost(p)[0]
    # Cross-repeat oracles average costs within matched groups, then act on the other repeat.
    for key, twins in [
        ("exterior", [0, 1, 2, 3]),
        ("exterior_material", [0, 1]),
        ("exterior_ballast", [0, 2]),
        ("individual", [0]),
    ]:
        scores = []
        for repeat in (0, 1):
            rank = np.stack([costs[rows ^ v, repeat] for v in twins]).mean(0)
            scores.append(evaluate(p[:, 1 - repeat : 2 - repeat], rank.argmin(-1)))
        vals["reference_" + key] = np.mean(scores, axis=0)
    vals["same_execution_oracle"] = np.mean(
        [evaluate(p[:, r : r + 1], costs[:, r].argmin(-1)) for r in (0, 1)], axis=0
    )
    xy, ang = cost(p)[1:]
    result["any_success_available"] = (
        ((xy <= 0.020) & (ang <= np.deg2rad(15)) & (p[:, :, None, :, 3] == 0))
        .any(-1)
        .mean()
        .item()
    )
    for key, v in vals.items():
        result["selectors"][key] = summary(v, ids)
    pairs = [
        (f"{a}-{s}", f"{b}-{s}")
        for s in (31, 67)
        for a, b in [
            ("static", "ordered"),
            ("pooled", "ordered"),
            ("shuffled", "ordered"),
            ("static", "pooled"),
        ]
    ]
    pairs += [
        (f"ordered-{s}-{factor}", f"ordered-{s}")
        for s in (31, 67)
        for factor in ("swap_material", "swap_ballast")
    ]
    rng = np.random.default_rng(945)
    groups = rng.integers(0, len(ids) // 4, (3000, len(ids) // 4))
    for a, b in pairs:
        d = (vals[a] - vals[b]).reshape(-1, 4, 4).mean(1)
        ci = np.percentile(d[groups].mean(1), [2.5, 97.5], axis=0)
        result["paired_95"][a + " minus " + b] = [d.mean(0).tolist(), *ci.tolist()]
    np.savez_compressed(BANK / f"{kind}-choices.npz", **choices)
    (D / f"{kind}.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["cart", "tote"])
    parser.add_argument("--ablate", action="store_true")
    args = parser.parse_args()
    run(args.kind, args.ablate)
