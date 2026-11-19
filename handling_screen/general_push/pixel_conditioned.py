"""Learn the observation code directly from RGB pixels with the shared action geometry head."""

import json
import numpy as np
import torch
from bench import A, BANK, D, FOLDS, SHAPES
from conditioned import DOMAINS, fit, infer, pack, summarize, by_shape
from evaluation import cost, score
from transfer_bank import ACTIONS


def dataset(domain, indices=None):
    g, _, y, p, basis, ids = pack(domain, indices)
    arr = []
    for i in range(len(SHAPES)) if indices is None else indices:
        with np.load(BANK / f"{domain}-{i:02}.npz") as f:
            im = f["clips"]
        n, probes, t, h, w, _ = im.shape
        small = im.reshape(n, probes, t, 16, h // 16, 16, w // 16, 3).mean(
            (4, 6), dtype=np.float32
        )
        # Shared camera background and identical scale for all methods.
        arr.append(
            ((small - np.array([236, 232, 221], dtype=np.float32)) / 128).reshape(
                n, probes, t, -1
            )
        )
    return g, torch.tensor(np.concatenate(arr)), y, p, basis, ids


def color_moments(clip, span):
    """RGB histograms and their spatial moments, without a foreground label."""
    probes, frames, h, w, _ = clip.shape
    y, x = np.indices((h, w))
    x = ((x + 0.5 - w / 2) * span / w / 0.10).ravel()
    y = ((h / 2 - 0.5 - y) * span / h / 0.10).ravel()
    q = (clip // 64).astype(int)
    bins = (q[..., 0] * 16 + q[..., 1] * 4 + q[..., 2]).reshape(-1, h * w)
    hist = []
    for b in bins:
        n = np.bincount(b, minlength=64)
        m = np.stack(
            [
                np.bincount(b, weights=weight, minlength=64)
                for weight in (x, y, x * x, x * y, y * y)
            ],
            -1,
        ) / np.maximum(n[:, None], 1)
        # Fixed shrinkage expresses the uncertainty of sparsely occupied color bins.
        hist.append(
            np.column_stack([np.sqrt(n) / 16, m * n[:, None] / (n[:, None] + 5)])
        )
    moments = np.array(hist, dtype=np.float32).reshape(probes, frames, -1)
    first = np.broadcast_to(moments[:, :1], moments.shape)
    return np.concatenate([first, moments - first], axis=-1)


def moment_dataset(domain, indices=None):
    g, _, y, p, basis, ids = pack(domain, indices)
    desc = []
    for i in range(len(SHAPES)) if indices is None else indices:
        with np.load(BANK / f"{domain}-{i:02}.npz") as f:
            spans = f["traits"][:, -1] if domain == "general" else f["spans"]
            desc.extend(color_moments(im, s) for im, s in zip(f["clips"], spans))
    return g, torch.from_numpy(np.array(desc)), y, p, basis, ids


def run(moments=False):
    loader = moment_dataset if moments else dataset
    ds = {d: loader(d) for d in DOMAINS}
    vals = {d: {} for d in DOMAINS}
    for fold in FOLDS:
        mask = {d: np.isin(ds[d][-1][:, 0], fold) for d in DOMAINS}
        for seed in (31, 67):
            for mode in ("static", "endpoints", "pooled", "ordered", "shuffled"):
                key = f"{mode}-{seed}"
                model, mu, sd = fit(ds["general"], ~mask["general"], mode, seed)
                for d, data in ds.items():
                    ix = mask[d]
                    pred = infer(
                        model, mu, sd, data, ix, A if d == "general" else ACTIONS
                    )
                    p = data[3][ix]
                    c, ok = cost(p)
                    v = score(c, ok, cost(pred)[0].argmin(-1))
                    xy = (
                        np.linalg.norm(pred[:, None, :, :2] - p[..., :2], axis=-1).mean(
                            (1, 2)
                        )
                        * 1000
                    )
                    if key not in vals[d]:
                        vals[d][key] = np.empty((len(ix), 3))
                    vals[d][key][ix] = np.column_stack([v, xy])
        print("rgb", fold, flush=True)
    rep = {}
    for d in DOMAINS:
        ids = ds[d][-1]
        sels = {k: summarize(v, ids) for k, v in vals[d].items()}
        rng = np.random.default_rng(7737)
        ix = rng.integers(len(SHAPES), size=(5000, len(SHAPES)))
        pairs = {}
        for a, b in [
            ("pooled", "static"),
            ("ordered", "static"),
            ("ordered", "pooled"),
            ("ordered", "shuffled"),
            ("ordered", "endpoints"),
        ]:
            delta = by_shape(
                np.mean(
                    [vals[d][f"{a}-{s}"] - vals[d][f"{b}-{s}"] for s in (31, 67)],
                    axis=0,
                ),
                ids,
            )
            pairs[a + "_minus_" + b] = dict(
                mean=delta.mean(0).tolist(),
                object_bootstrap_95=np.percentile(
                    delta[ix].mean(1), [2.5, 97.5], axis=0
                ).tolist(),
            )
        rep[d] = dict(
            selectors=sels,
            paired=pairs,
            metrics=["pose_cost_mm", "success_fraction", "xy_forecast_error_mm"],
        )
    (D / ("color-moments.json" if moments else "pixel-conditioned.json")).write_text(
        json.dumps(rep, indent=2) + "\n"
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--moments", action="store_true")
    run(parser.parse_args().moments)
