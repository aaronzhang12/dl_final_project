"""Source-supervised system identification from RGB, with an explicit simulator action decoder."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from bench import BANK, D, FOLDS, PROBES, setup, run
from transfer_bank import ACTIONS
from new_shapes import register
from identify import settings
from outlines import boundary

MODES = ("static", "endpoints", "pooled", "ordered", "shuffled")
KEYS = [f"{m}-{s}" for m in MODES for s in (31, 67)]


def properties(case):
    hull = case[0][2]
    pts, weights = case[1:3]
    design = (pts - pts.mean(0)) / (np.ptp(hull, axis=0) / 2)
    slope = np.linalg.lstsq(
        design, np.log(weights) - np.log(weights).mean(), rcond=None
    )[0]
    return [case[-1], *slope]


def read(domain, indices):
    from conditioned import observe, geometry

    feats = []
    obs = []
    labels = []
    ids = []
    for i in indices:
        f = np.load(BANK / f"{domain}-{i:02}.npz")
        spans = f["traits"][:, -1] if domain == "general" else f["spans"]
        for j, (clip, span) in enumerate(zip(f["clips"], spans)):
            build = j if domain == "general" else 40 + j
            case = setup(i, build)
            hull = case[0][2]
            sig, *im = observe(clip, span)
            args = {"query": boundary(i, build).hit} if domain == "section" else {}
            g, _ = geometry(hull, PROBES, *im, **args)
            feats.append(np.array(g).ravel())
            obs.append(sig)
            ids.append(i)
            if domain == "general":
                mu, sx, sy = properties(case)
                labels.append([(mu - 0.41) / 0.24, sx, sy])
    return tuple(np.array(x, dtype=np.float32) for x in (feats, obs, labels)), np.array(
        ids
    )


def train(mode, seed, data, mask, other):
    import torch
    from torch import nn

    torch.set_num_threads(2)
    torch.manual_seed(seed)
    gx, ob, y = [torch.FloatTensor(x[mask]) for x in data]
    mu = gx.mean(0)
    sd = gx.std(0).clamp_min(0.1)

    class Estimator(nn.Module):
        def __init__(self):
            super().__init__()
            self.frame = nn.Sequential(
                nn.Linear(ob.shape[-1], 24), nn.Tanh(), nn.Linear(24, 24), nn.Tanh()
            )
            self.rnn = nn.GRU(24, 24, batch_first=True)
            self.readout = nn.Sequential(
                nn.Linear(gx.shape[-1] + 48, 80),
                nn.SiLU(),
                nn.Linear(80, 48),
                nn.SiLU(),
                nn.Linear(48, 3),
            )

        def forward(self, g, x):
            n, p, t, _ = x.shape
            f = self.frame(x).reshape(n * p, t, 24)
            if mode in ("static", "endpoints"):
                z = f[:, 0 if mode == "static" else -1]
            elif mode == "pooled":
                z = f.mean(1)
            else:
                if mode == "shuffled":
                    idx = torch.rand(n * p, t).argsort(1)
                    f = f.gather(1, idx[..., None].expand_as(f))
                z = self.rnn(f)[1][0]
            return self.readout(torch.cat([(g - mu) / sd, z.reshape(n, -1)], dim=1))

    model = Estimator()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015)
    for epoch in range(90):
        if epoch == 65:
            opt.param_groups[0]["lr"] = 0.0006
        for ix in torch.randperm(len(gx)).split(48):
            opt.zero_grad()
            nn.functional.smooth_l1_loss(
                model(gx[ix], ob[ix]), y[ix], beta=0.2
            ).backward()
            opt.step()
    g, x = map(torch.FloatTensor, other)
    with torch.no_grad():
        pred = (
            torch.stack([model(g, x) for _ in range(8 if mode == "shuffled" else 1)])
            .mean(0)
            .numpy()
        )
    # Clip only to source generation ranges.
    pred[:, 0] = np.clip(0.41 + 0.24 * pred[:, 0], 0.17, 0.65)
    pred[:, 1:] = np.clip(pred[:, 1:], -1.15, 1.15)
    return pred


def encode():
    register()
    source, source_ids = read("general", range(19))
    A, ia = read("fresh", range(19))
    B, ib = read("section", range(19, 27))
    g, o = [np.concatenate([A[k], B[k]]) for k in (0, 1)]
    ids = np.concatenate([ia, ib])
    res = np.empty((len(ids), len(KEYS), 3))
    for fold in FOLDS + [list(range(19, 27))]:
        target = np.isin(ids, fold)
        train_mask = ~np.isin(source_ids, fold)
        for k, key in enumerate(KEYS):
            mode, seed = key.split("-")
            res[target, k] = train(
                mode, int(seed), source, train_mask, (g[target], o[target])
            )
    np.savez_compressed(
        BANK / "hybrid-estimates.npz",
        params=res.reshape(27, 8, len(KEYS), 3),
        keys=KEYS,
    )


def execute(i):
    register()
    params = np.load(BANK / "hybrid-estimates.npz")["params"][i]
    out = []
    for j, row in enumerate(params):
        case = setup(i, 40 + j)
        bd = boundary(i, 40 + j) if i >= 19 else None
        pred = []
        for param in row:
            guess = settings(case, param)
            pred.append(
                [
                    run(guess, cmd, 788031 + i * 100 + 2 * j, boundary=bd)[0]
                    for cmd in ACTIONS
                ]
            )
        out.append(pred)
    np.savez_compressed(BANK / f"hybrid-{i:02}.npz", poses=out)


def report():
    from evaluation import cost, score

    register()
    saved_params = np.load(BANK / "hybrid-estimates.npz")["params"]

    report = {}
    for name, domain, ix in [
        ("original", "fresh", range(19)),
        ("extra", "section", range(19, 27)),
    ]:
        p = np.concatenate(
            [np.load(BANK / f"{domain}-{i:02}.npz")["poses"] for i in ix]
        )
        q = np.concatenate([np.load(BANK / f"hybrid-{i:02}.npz")["poses"] for i in ix])
        c, ok = cost(p)
        sel = {}
        vals = {}
        for k, key in enumerate(KEYS):
            pred = q[:, k]
            val = score(c, ok, cost(pred)[0].argmin(-1))
            xy = (
                np.linalg.norm(pred[:, None, :, :2] - p[..., :2], axis=-1).mean((1, 2))
                * 1000
            )
            by = np.column_stack([val, xy]).reshape(len(ix), 8, 3).mean(1)
            vals[key] = by
            sel[key] = dict(mean=by.mean(0).tolist(), by_shape=by.tolist())
        rng = np.random.default_rng(1337)
        boot = rng.integers(len(ix), size=(5000, len(ix)))
        contrasts = {}
        prior_path = "identification.json" if name == "original" else "section-id.json"
        prior = np.array(
            json.loads((D / prior_path).read_text())[name]["selectors"]["prior"][
                "by_shape"
            ]
        )
        for a, b in [
            ("pooled", "prior"),
            ("pooled", "static"),
            ("ordered", "pooled"),
            ("ordered", "shuffled"),
            ("endpoints", "prior"),
        ]:
            ds = np.mean(
                [
                    vals[f"{a}-{s}"] - (prior if b == "prior" else vals[f"{b}-{s}"])
                    for s in (31, 67)
                ],
                axis=0,
            )
            contrasts[a + "_minus_" + b] = dict(
                mean=ds.mean(0).tolist(),
                object_bootstrap_95=np.percentile(
                    ds[boot].mean(1), [2.5, 97.5], axis=0
                ).tolist(),
            )
        truth = np.array([[properties(setup(i, j)) for j in range(40, 48)] for i in ix])
        param_rmse = {
            key: np.sqrt(
                np.mean((saved_params[list(ix), :, k] - truth) ** 2, axis=(0, 1))
            ).tolist()
            for k, key in enumerate(KEYS)
        }
        report[name] = dict(
            parameter_rmse_mu_slope_x_slope_y=param_rmse,
            selectors=sel,
            paired=contrasts,
            metrics=["pose_cost_mm", "success_fraction", "xy_forecast_error_mm"],
        )
    (D / "hybrid-results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("encode", "execute", "report"))
    stage = parser.parse_args().stage
    if stage == "encode":
        encode()
    if stage == "execute":
        with ProcessPoolExecutor(max_workers=5) as ex:
            list(ex.map(execute, range(27)))
    if stage == "report":
        report()
