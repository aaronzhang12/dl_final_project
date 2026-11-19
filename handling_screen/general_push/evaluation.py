"""Shape-family-out RGB outcome models and equal-budget correction policies."""

import json
import numpy as np
import torch
from torch import nn
from bench import BANK, D, FOLDS, A, GOALS, SHAPES

torch.set_num_threads(2)


def features(c):
    n, p, t, h, w, _ = c.shape
    pixels = (
        c.reshape(n, p, t, 16, h // 16, 16, w // 16, 3)
        .mean((4, 6), dtype=np.float32)
        .reshape(n, p, t, -1)
        / 128
        - 1
    )
    c = c.astype(np.int16)
    rgb = np.moveaxis(c, -1, 0)
    mask = (rgb[1] - rgb[0] > 25) & (rgb[2] - rgb[0] > 35)
    gold = (rgb[0] > 220) & (rgb[2] < 150) & (rgb[1] > 150)
    yy, xx = np.indices((h, w))

    def moment(b, field):
        return (b * field).sum((-2, -1)) / b.sum((-2, -1)).clip(1)

    x, y = moment(mask, xx), moment(mask, yy)
    tr = np.stack(
        [
            x,
            y,
            moment(gold, xx) - x,
            moment(gold, yy) - y,
            np.sqrt((moment(mask, xx**2) - x * x).clip(0)),
            np.sqrt((moment(mask, yy**2) - y * y).clip(0)),
        ],
        -1,
    )
    tr = np.concatenate(
        [tr[:, :, 0], tr[:, :, -1] - tr[:, :, 0], tr.mean(2), tr.std(2)], -1
    ).reshape(n, -1)
    return pixels, tr.astype(np.float32)


def pack(phase):
    xs = []
    ts = []
    p = []
    ids = []
    starts = []
    for i in range(len(SHAPES)):
        f = np.load(BANK / f"{phase}-{i:02}.npz")
        c = f["clips"]
        poses = f["poses"]
        if phase == "correct":
            start = f["starts"]
            # Predict the second displacement in the settled body's local coordinates.
            delta = poses[..., :2] - start[:, :, None, :2]
            yaw = start[:, :, 2, None]
            poses = np.stack(
                [
                    delta[..., 0] * np.cos(yaw) + delta[..., 1] * np.sin(yaw),
                    -delta[..., 0] * np.sin(yaw) + delta[..., 1] * np.cos(yaw),
                    poses[..., 2] - yaw,
                ],
                -1,
            )
            poses = poses.reshape(-1, 1, *poses.shape[2:])
            c = c.reshape(-1, 1, *c.shape[2:])
            starts.extend(start.reshape(-1, 3))
            ids.extend((i, j) for j in range(24) for _ in (0, 1))
        else:
            ids.extend((i, j) for j in range(24))
        pix, tr = features(c)
        xs.append(pix)
        ts.append(tr)
        p.append(poses)
    return (
        np.concatenate(xs),
        np.concatenate(ts),
        np.concatenate(p),
        np.array(ids),
        np.array(starts),
    )


class Predictor(nn.Module):
    def __init__(self, mode, views, na, tracked):
        super().__init__()
        self.mode = mode
        self.frame = nn.Sequential(nn.Linear(768, 40), nn.LayerNorm(40), nn.GELU())
        self.gru = nn.GRU(40, 40, batch_first=True)
        self.code = nn.Sequential(
            nn.Linear(tracked if mode == "tracked" else views * 40, 40),
            nn.GELU(),
            nn.Linear(40, 8),
        )
        self.head = nn.Sequential(
            nn.Linear(8 + 40, 96),
            nn.GELU(),
            nn.Linear(96, 96),
            nn.GELU(),
            nn.Linear(96, na * 4),
        )

    def forward(self, x, t):
        first = self.frame(x[:, 0, 0])
        if self.mode == "tracked":
            z = t
        elif self.mode == "static":
            z = first.repeat(1, x.shape[1])
        else:
            n, p, frames, _ = x.shape
            f = self.frame(x).reshape(n * p, frames, 40)
            if self.mode == "pooled":
                z = f.mean(1)
            elif self.mode == "endpoints":
                z = (f[:, 0] + f[:, -1]) / 2
            else:
                if self.mode == "shuffled":
                    ix = torch.rand(f.shape[:2]).argsort(1)
                    f = f.gather(1, ix[:, :, None].expand_as(f))
                z = self.gru(f)[1][0]
            z = z.reshape(n, -1)
        return self.head(torch.cat([first, self.code(z)], -1)).reshape(len(x), -1, 4)


def cost(p, pose=True):
    xy = np.linalg.norm(p[..., None, :, :2] - GOALS[:, None, :2], axis=-1)
    ang = abs(np.angle(np.exp(1j * (p[..., None, :, 2] - GOALS[:, None, 2]))))
    return (
        np.hypot(1000 * xy, 100 * np.sin(ang / 2)) if pose else 1000 * xy,
        (xy <= 0.020) & ((ang <= np.deg2rad(20)) if pose else True),
    )


def compose(start, disp):
    a = start[..., 2, None]
    return np.stack(
        [
            start[..., 0, None] + np.cos(a) * disp[..., 0] - np.sin(a) * disp[..., 1],
            start[..., 1, None] + np.sin(a) * disp[..., 0] + np.cos(a) * disp[..., 1],
            a + disp[..., 2],
        ],
        -1,
    )


def score(c, ok, choice):
    idx = choice[:, None, :, None]
    return np.stack(
        [np.take_along_axis(v, idx, -1)[..., 0].mean((1, 2)) for v in (c, ok)], -1
    )


def fit(mode, seed, x, t, p, source):
    torch.manual_seed(seed)
    model = Predictor(mode, x.shape[1], p.shape[-2], t.shape[-1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015)
    y = torch.FloatTensor(
        np.stack(
            [p[..., 0] * 10, p[..., 1] * 15, np.cos(p[..., 2]), np.sin(p[..., 2])], -1
        ).mean(1)
    )
    tr = torch.FloatTensor((t - t[source].mean(0)) / t[source].std(0).clip(0.10))
    img = torch.from_numpy(x)
    ii = torch.LongTensor(np.flatnonzero(source))
    for _ in range(85):
        for ix in ii[torch.randperm(len(ii))].split(48):
            opt.zero_grad()
            nn.functional.smooth_l1_loss(
                model(img[ix], tr[ix]), y[ix], beta=0.20
            ).backward()
            opt.step()
    with torch.no_grad():
        pred = (
            torch.stack(
                [
                    torch.cat(
                        [
                            model(img[ix], tr[ix])
                            for ix in torch.LongTensor(np.flatnonzero(~source)).split(
                                64
                            )
                        ]
                    )
                    for _ in range(6 if mode == "shuffled" else 1)
                ]
            )
            .mean(0)
            .numpy()
        )
    return np.stack(
        [pred[..., 0] / 10, pred[..., 1] / 15, np.arctan2(pred[..., 3], pred[..., 2])],
        -1,
    )


def summarize(v, ids):
    shapes = np.stack([v[ids[:, 0] == i].mean(0) for i in range(len(SHAPES))])
    return dict(
        mean=shapes.mean(0).tolist(),
        by_shape=shapes.tolist(),
        uniform_mass=v[ids[:, 1] < 4].mean(0).tolist(),
        variable_mass=v[ids[:, 1] >= 4].mean(0).tolist(),
    )


def run(phase):
    x, t, p, ids, start = pack(phase)
    allposes = compose(start[:, None], p) if phase == "correct" else p
    c, ok = cost(allposes)
    vals = {}
    choices = {}
    prediction = {}

    def save(key, mask, pick):
        if key not in vals:
            vals[key] = np.zeros((len(ids), 2))
            choices[key] = np.zeros((len(ids), len(GOALS)), int)
        vals[key][mask] = score(c[mask], ok[mask], pick)
        choices[key][mask] = pick

    for fold in FOLDS:
        test = np.isin(ids[:, 0], fold)
        source = ~test
        common = cost(p[source])[0].mean((0, 1)).argmin(-1)
        if phase == "correct":
            shared = p[source].mean((0, 1))
            # Circular mean for headings.
            shared[:, 2] = np.angle(np.exp(1j * p[source, ..., 2]).mean((0, 1)))
            save(
                "shared_feedback",
                test,
                cost(compose(start[test], shared[None]))[0].argmin(-1),
            )
            save("stop_after_first", test, np.zeros((test.sum(), len(GOALS)), int))
        else:
            save("goal_only", test, np.tile(common, (test.sum(), 1)))
        for mode in ["static", "tracked", "endpoints", "pooled", "ordered", "shuffled"]:
            for seed in [31, 67]:
                key = f"{mode}-{seed}"
                pred = fit(mode, seed, x, t, p, source)
                if phase == "correct":
                    pred[:, 0] = (
                        0  # The stop command leaves the observed pose unchanged.
                    )
                    if mode == "static":
                        # Estimate the first endpoint under the same shape split and trained still-only model.
                        saved = np.load(BANK / "general-predictions.npz")[key]
                        first = np.flatnonzero((A == [0, 0, 0.065, 0.32]).all(1)).item()
                        forecast = np.repeat(saved[:, first], 2, axis=0)[test]
                        save(
                            key + "-open",
                            test,
                            cost(compose(forecast, pred))[0].argmin(-1),
                        )
                    pred = compose(start[test], pred)
                else:
                    if key not in prediction:
                        prediction[key] = np.zeros((len(ids), len(A), 3))
                    prediction[key][test] = pred
                save(key, test, cost(pred)[0].argmin(-1))
        print(phase, fold, flush=True)
    rep = {
        "metrics": ["mean_pose_cost_mm", "success_fraction"],
        "selectors": {k: summarize(v, ids) for k, v in vals.items()},
    }

    def paired(a, b):
        diff = vals[a] - vals[b]
        m = np.stack([diff[ids[:, 0] == i].mean(0) for i in range(len(SHAPES))])
        boot = np.random.default_rng(42311).integers(len(m), size=(5000, len(m)))
        return {
            "mean": m.mean(0).tolist(),
            "object_bootstrap_95": np.percentile(
                m[boot].mean(1), [2.5, 97.5], axis=0
            ).tolist(),
        }

    pairs = [
        ("static", "pooled"),
        ("static", "ordered"),
        ("pooled", "ordered"),
        ("shuffled", "ordered"),
    ]
    rep["paired"] = {
        f"{a}_minus_{b}-{s}": paired(f"{a}-{s}", f"{b}-{s}")
        for s in (31, 67)
        for a, b in pairs
    }
    if phase == "general":
        np.savez_compressed(BANK / "general-predictions.npz", **prediction)
        rep["prediction_xy_mm"] = {
            k: float(
                np.linalg.norm(v[:, None, :, :2] - p[..., :2], axis=-1).mean() * 1000
            )
            for k, v in prediction.items()
        }
        rep["headroom"] = {}
        for pose in [True, False]:
            co, su = cost(allposes, pose)
            restricted = {}
            for key, mask in [("full", np.ones(len(A), bool))] + [
                (lab, A[:, j] == np.median(A[:, j]))
                for j, lab in enumerate(
                    [
                        "center_contact",
                        "normal_approach",
                        "middle_stroke",
                        "middle_speed",
                    ]
                )
            ]:
                idx = np.where(mask, co[:, ::-1], np.inf).argmin(-1)[..., None]
                vv = np.stack(
                    [
                        np.take_along_axis(v, idx, -1)[..., 0].mean((1, 2))
                        for v in (co, su)
                    ],
                    -1,
                )
                restricted[key] = summarize(vv, ids)
            rep["headroom"]["pose" if pose else "position"] = restricted
    (D / f"{phase}-results.json").write_text(json.dumps(rep, indent=2) + "\n")
    np.savez_compressed(BANK / f"{phase}-choices.npz", **choices)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("general", "correct"))
    run(parser.parse_args().phase)
