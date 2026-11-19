"""Share a physical-coordinate endpoint model across actions and held-out shape families."""

import json
import numpy as np
import torch
from torch import nn
from bench import A, BANK, D, FOLDS, PROBES, SHAPES, contact_geometry, setup
from evaluation import cost, score
from transfer_bank import ACTIONS

MODES = (
    "static",
    "first_probe",
    "second_probe",
    "endpoints",
    "pooled",
    "ordered",
    "shuffled",
)
DOMAINS = ("general", "fresh", "cross")
torch.set_num_threads(2)


def observe(clip, span, probe_lengths=None):
    """Calibrated overhead image moments. No simulation pose or latent used."""
    rgb = clip.astype(np.int16)
    r, g, b = rgb.transpose(4, 0, 1, 2, 3)
    body = (g - r > 25) & (b - r > 35)
    mark = (r > 220) & (b < 150) & (g > 150)
    mask = body | mark
    assert np.all(mask.sum((-2, -1)) > 8) and np.all(mark.sum((-2, -1)) > 0)
    h, w = clip.shape[-3:-1]
    y, x = np.indices((h, w))
    xy = np.stack(
        [(0.5 + x - w / 2) * span / w + 0.025, (h / 2 - y - 0.5) * span / h], -1
    )

    def ctr(seg):
        return np.einsum("pthw,hwk->ptk", seg, xy) / seg.sum((-1, -2))[..., None]

    centers = ctr(mask)
    marker = ctr(mark)
    points = xy[mask[0, 0]]
    cent = points.mean(0)
    cov = np.cov(points.T, bias=True)
    radius = np.sqrt(np.trace(cov))
    lengths = (
        np.array(PROBES)[:, 2] if probe_lengths is None else np.asarray(probe_lengths)
    )
    delta = (centers - centers[:, :1]) / lengths[:, None, None]
    vec = marker - centers
    ray0 = vec[:, :1] / np.linalg.norm(vec[:, :1], axis=-1, keepdims=True).clip(0.003)
    rel = (vec - vec[:, :1]) / radius
    # Include shape rotation cues even if the bright marker lies near the center.
    dx = xy[..., 0] - centers[..., 0, None, None]
    dy = xy[..., 1] - centers[..., 1, None, None]

    def moment(v):
        return (mask * v).sum((-1, -2)) / mask.sum((-1, -2))

    moments = np.stack([moment(dx * dx - dy * dy), moment(2 * dx * dy)], -1) / radius**2
    obs = np.concatenate(
        [delta, rel, (rel * ray0).sum(-1, keepdims=True), moments - moments[:, :1]], -1
    )
    return obs, points, cent, cov, radius


def geometry(
    hull, cmds, points, center, cov, radius, sides=None, query=contact_geometry
):
    rows = []
    bases = []
    for j, (off, inc, length, speed) in enumerate(cmds):
        hit = query(hull, off, 0 if sides is None else sides[j])
        n = -np.array(hit.normal)
        u = np.array([[np.cos(inc), -np.sin(inc)], [np.sin(inc), np.cos(inc)]]) @ n
        basis = np.array([u, [-u[1], u[0]]])
        lever = basis @ (np.array(hit.point) - center) / radius
        projection = (points - center) @ basis.T / radius
        cov_uv = basis @ cov @ basis.T / radius**2
        yaw = -lever[1] / (1 + lever @ lever)
        vel = np.array([1 + yaw * lever[1], -yaw * lever[0]])
        rows.append(
            [
                *lever,
                *(basis @ center / radius),
                *projection.min(0),
                *projection.max(0),
                *cov_uv[np.triu_indices(2)],
                *u,
                np.cos(inc),
                np.sin(inc),
                length / radius,
                speed / 0.32,
                radius / 0.05,
                *vel,
                yaw * length / radius,
            ]
        )
        bases.append(basis)
    return rows, bases


def pack(domain, indices=None):
    cmd = A if domain == "general" else ACTIONS
    geom = []
    obs = []
    basis = []
    poses = []
    ids = []
    for i in range(len(SHAPES)) if indices is None else indices:
        with np.load(BANK / f"{domain}-{i:02}.npz") as data:
            clips = data["clips"]
            spans = data["traits"][:, -1] if domain == "general" else data["spans"]
            poses.extend(data["poses"])
        for j, (clip, span) in enumerate(zip(clips, spans)):
            build = (
                j
                if domain == "general"
                else 40 + (j if domain in ("fresh", "section") else 0)
            )
            sig, *visual = observe(clip, span)
            query = contact_geometry
            if domain == "section":
                from outlines import boundary

                query = boundary(i, build).hit
            g, b = geometry(setup(i, build)[0][2], cmd, *visual, query=query)
            geom.append(g)
            obs.append(sig)
            basis.append(b)
            ids.append([i, j])
    inputs = [torch.tensor(np.asarray(x), dtype=torch.float32) for x in (geom, obs)]
    p = np.array(poses)
    basis = np.array(basis)
    uv = np.einsum("naij,nraj->nrai", basis, p[..., :2]) / cmd[:, 2, None]
    y = np.concatenate([uv, np.sin(p[..., 2:3]), np.cos(p[..., 2:3])], -1).mean(1)
    return *inputs, torch.tensor(y, dtype=torch.float32), p, basis, np.array(ids)


class Outcome(nn.Module):
    def __init__(self, mode, ng, no):
        super().__init__()
        self.mode = mode
        self.frame = nn.Sequential(
            nn.Linear(no, 24), nn.Tanh(), nn.Linear(24, 20), nn.Tanh()
        )
        self.seq = nn.GRU(20, 20, batch_first=True)
        self.code = nn.Sequential(nn.Linear(40, 24), nn.Tanh(), nn.Linear(24, 8))
        self.readout = nn.Sequential(
            nn.Linear(ng + 8, 80),
            nn.SiLU(),
            nn.Linear(80, 80),
            nn.SiLU(),
            nn.Linear(80, 4),
        )

    def forward(self, g, obs):
        n, p, t, _ = obs.shape
        f = self.frame(obs).reshape(n * p, t, 20)
        if self.mode in ("ordered", "shuffled"):
            if self.mode == "shuffled":
                perm = torch.rand(n * p, t).argsort(1)
                f = f.gather(1, perm[..., None].expand_as(f))
            z = self.seq(f)[1][0]
        elif self.mode in ("static", "endpoints"):
            z = f[:, 0 if self.mode == "static" else -1]
        else:
            z = f.mean(1)
        z = z.reshape(n, p, 20)
        if self.mode == "first_probe":
            z = z * torch.tensor([1.0, 0.0])[None, :, None]
        if self.mode == "second_probe":
            z = z * torch.tensor([0.0, 1.0])[None, :, None]
        code = self.code(z.reshape(n, -1))
        return self.readout(
            torch.cat([g, code[:, None].expand(-1, g.shape[1], -1)], -1)
        )


def fit(data, split, mode, seed):
    g, obs, y, *_ = data
    g, obs, y = g[split], obs[split], y[split]
    mu = g.mean((0, 1))
    sd = g.std((0, 1)).clamp_min(0.08)
    g = (g - mu) / sd
    torch.manual_seed(seed)
    model = Outcome(mode, g.shape[-1], obs.shape[-1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.0017)
    for epoch in range(70):
        if epoch == 50:
            opt.param_groups[0]["lr"] = 0.00065
        for ix in torch.randperm(len(g)).split(48):
            acts = torch.randperm(g.shape[1])[:32]
            opt.zero_grad()
            pred = model(g[ix][:, acts], obs[ix])
            nn.functional.smooth_l1_loss(pred, y[ix][:, acts], beta=0.15).backward()
            opt.step()
    return model, mu, sd


def infer(model, mu, sd, data, ix, cmd):
    g, ob, _, _, basis, _ = data
    with torch.no_grad():
        xx = (g[ix] - mu) / sd
        est = (
            torch.stack(
                [model(xx, ob[ix]) for _ in range(8 if model.mode == "shuffled" else 1)]
            )
            .mean(0)
            .numpy()
        )
    xy = np.einsum("naij,nai->naj", basis[ix], est[..., :2]) * cmd[:, 2, None]
    return np.concatenate([xy, np.arctan2(est[..., 2:3], est[..., 3:4])], -1)


def by_shape(vals, ids):
    return np.stack([vals[ids[:, 0] == i].mean(0) for i in range(len(SHAPES))])


def summarize(vals, ids):
    by = by_shape(vals, ids)
    return {"mean": by.mean(0).tolist(), "by_shape": by.tolist()}


def run():
    data = {d: pack(d) for d in DOMAINS}
    pred = {d: {} for d in DOMAINS}
    for fold in FOLDS:
        masks = {d: np.isin(v[-1][:, 0], fold) for d, v in data.items()}
        for mode in MODES:
            for seed in [31, 67]:
                model, mu, sd = fit(data["general"], ~masks["general"], mode, seed)
                key = f"{mode}-{seed}"
                for d in DOMAINS:
                    a = A if d == "general" else ACTIONS
                    if key not in pred[d]:
                        pred[d][key] = np.empty((len(data[d][-1]), len(a), 3))
                    pred[d][key][masks[d]] = infer(model, mu, sd, data[d], masks[d], a)
        print("conditioned", fold, flush=True)
    report = {}
    for d in DOMAINS:
        _, _, _, p, _, ids = data[d]
        c, ok = cost(p)
        sels = {}
        picked = {}
        vals = {}

        def evaluate(name, est):
            pick = cost(est)[0].argmin(-1)
            result = score(c, ok, pick)
            xy = (
                np.linalg.norm(est[:, None, :, :2] - p[..., :2], axis=-1).mean((1, 2))
                * 1000
            )
            values = np.column_stack([result, xy])
            vals[name] = by_shape(values, ids)
            sels[name] = summarize(values, ids)
            picked[name] = pick

        for name, est in pred[d].items():
            evaluate(name, est)
            if d == "cross" and name.split("-")[0] in (
                "pooled",
                "ordered",
                "endpoints",
            ):
                for flag, label in [(1, "surface"), (2, "density")]:
                    swap = np.arange(len(est)) ^ flag
                    assert np.all(ids[:, 0] == ids[swap, 0])
                    evaluate(name + "-swap-" + label, est[swap])
        ix = c[:, ::-1].argmin(-1)[..., None]
        oracle = np.stack(
            [np.take_along_axis(v, ix, -1)[..., 0].mean((1, 2)) for v in (c, ok)], -1
        )
        pairs = [
            ("ordered", "pooled"),
            ("ordered", "shuffled"),
            ("pooled", "static"),
            ("endpoints", "static"),
            ("pooled", "first_probe"),
            ("pooled", "second_probe"),
            ("ordered", "endpoints"),
        ]
        boot = np.random.default_rng(12984).integers(
            len(SHAPES), size=(5000, len(SHAPES))
        )

        def paired(delta):
            return dict(
                mean=delta.mean(0).tolist(),
                object_bootstrap_95=np.percentile(
                    delta[boot].mean(1), [2.5, 97.5], axis=0
                ).tolist(),
            )

        contrasts = {
            a
            + "_minus_"
            + b: paired(
                np.mean([vals[f"{a}-{s}"] - vals[f"{b}-{s}"] for s in (31, 67)], axis=0)
            )
            for a, b in pairs
        }
        if d == "cross":
            for mode in ("endpoints", "pooled", "ordered"):
                for label in ("surface", "density"):
                    contrasts[mode + "_swapped_minus_correct_" + label] = paired(
                        np.mean(
                            [
                                vals[f"{mode}-{s}-swap-{label}"] - vals[f"{mode}-{s}"]
                                for s in (31, 67)
                            ],
                            axis=0,
                        )
                    )
        report[d] = {
            "metrics": ["pose_cost_mm", "success_fraction", "xy_forecast_error_mm"],
            "selectors": sels,
            "opposite_repeat_oracle": summarize(oracle, ids),
            "paired": contrasts,
        }
        np.savez_compressed(BANK / f"{d}-conditioned-choices.npz", **picked)
    (D / "conditioned-results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run()
