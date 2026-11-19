"""How much push-selection information is in the clips if the contact physics is known?"""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import numpy as np
from bench import BANK, D, PROBES, setup, run, render
from transfer_bank import ACTIONS
from new_shapes import register

GRID = list(product((0.20, 0.41, 0.62), (-1.0, 0.0, 1.0), (-1.0, 0.0, 1.0)))


def settings(case, params):
    spec, pts, _, _, mass, _ = case
    mu, sx, sy = params
    lo, hi = spec[2].min(0), spec[2].max(0)
    weights = np.exp(((pts - (lo + hi) / 2) / ((hi - lo) / 2)) @ np.array([sx, sy]))
    weights /= weights.sum()
    return spec, pts, weights, weights @ pts, 0.40, mu


def signal(clip):
    rgb = clip.astype(np.int16)
    r, g, b = rgb.transpose(4, 0, 1, 2, 3)
    marker = (r > 220) & (b < 150) & (g > 150)
    body = ((g - r > 25) & (b - r > 35)) | marker
    yy, xx = np.indices(body.shape[-2:])

    def center(segment):
        n = segment.sum((-1, -2)).clip(1)
        return np.stack(
            [(segment * xx).sum((-1, -2)) / n, (segment * yy).sum((-1, -2)) / n], -1
        )

    cen = center(body)
    mark = center(marker)
    s = np.concatenate([cen, mark - cen], -1)
    return s - s[:, :1]


def collect(i, domain="fresh"):
    from outlines import boundary

    register()
    prefix = "identification" if domain == "fresh" else "section-id"
    file = BANK / f"{prefix}-{i:02}.npz"
    if file.exists():
        return
    data = np.load(BANK / f"{domain}-{i:02}.npz")
    clips = data["clips"]
    spans = data["spans"]
    rows = []
    best = []
    for j in range(8):
        case = setup(i, 40 + j)
        spec = case[0]
        bd = None if domain == "fresh" else boundary(i, 40 + j)
        observed = signal(clips[j])
        candidates = []
        for param in GRID:
            guess = settings(case, param)
            views = []
            for h, cmd in enumerate(PROBES):
                _, frames = run(
                    guess, cmd, 988210 + i * 100 + j * 2 + h, capture=True, boundary=bd
                )
                views.append(
                    [
                        np.asarray(render(spec, s, size=64, span=spans[j]))
                        for s in frames
                    ]
                )
            candidates.append(signal(np.array(views)))
        delta = np.array(candidates) - observed
        static = GRID.index((0.41, 0.0, 0.0))
        ids = (
            [static]
            + [
                int((x**2).mean(tuple(range(1, x.ndim))).argmin())
                for x in (delta[:, :, -1], delta.mean(2), delta)
            ]
            + [len(GRID)]
        )
        banks = {}
        for k in set(ids):
            guess = case if k == len(GRID) else settings(case, GRID[k])
            banks[k] = [
                run(guess, cmd, 788031 + i * 100 + 2 * j, boundary=bd)[0]
                for cmd in ACTIONS
            ]
        rows.append([banks[k] for k in ids])
        best.append(ids)
    np.savez_compressed(file, est=rows, ids=best)


def report(domain):
    from evaluation import cost, score

    register()
    indices = range(27) if domain == "fresh" else range(19, 27)
    prefix = "identification" if domain == "fresh" else "section-id"
    p = np.concatenate(
        [np.load(BANK / f"{domain}-{i:02}.npz")["poses"] for i in indices]
    )
    est = np.concatenate(
        [np.load(BANK / f"{prefix}-{i:02}.npz")["est"] for i in indices]
    )
    c, ok = cost(p)
    shape = np.repeat(list(indices), 8)
    report = {}
    for name, subset in (
        [("original", range(19)), ("extra", range(19, 27))]
        if domain == "fresh"
        else [("extra", range(19, 27))]
    ):
        sels = {}
        vals = {}
        for k, method in enumerate(
            ["prior", "final", "mean", "ordered", "true_physics"]
        ):
            v = score(c, ok, cost(est[:, k])[0].argmin(-1))
            xy = (
                np.linalg.norm(est[:, k, None, :, :2] - p[..., :2], axis=-1).mean(
                    (1, 2)
                )
                * 1000
            )
            by = np.array(
                [np.column_stack([v, xy])[shape == i].mean(0) for i in subset]
            )
            sels[method] = dict(mean=by.mean(0).tolist(), by_shape=by.tolist())
            vals[method] = by
        contrasts = {}
        boot = np.random.default_rng(55332).integers(
            len(subset), size=(5000, len(subset))
        )
        for a, b in [
            ("final", "prior"),
            ("mean", "prior"),
            ("ordered", "prior"),
            ("ordered", "mean"),
            ("ordered", "final"),
        ]:
            ds = vals[a] - vals[b]
            contrasts[a + "_minus_" + b] = dict(
                mean=ds.mean(0).tolist(),
                object_bootstrap_95=np.percentile(
                    ds[boot].mean(1), [2.5, 97.5], axis=0
                ).tolist(),
            )
        report[name] = dict(
            metrics=["pose_cost_mm", "success_fraction", "xy_forecast_error_mm"],
            selectors=sels,
            paired=contrasts,
        )
    (D / (prefix + ".json")).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--outline", action="store_true")
    args = parser.parse_args()
    domain = "section" if args.outline else "fresh"
    indices = range(19, 27) if args.outline else range(27)
    with ProcessPoolExecutor(max_workers=5) as pool:
        list(pool.map(collect, indices, [domain] * len(indices)))
    report(domain)
