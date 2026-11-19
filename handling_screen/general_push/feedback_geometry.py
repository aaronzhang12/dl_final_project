"""Estimate the corrective stroke in object coordinates from a common task-progress push."""

import json
import numpy as np
import torch
from bench import BANK, D, SHAPES, FOLDS, setup
from conditioned import observe, geometry, fit, infer, summarize
from corrections import FIRST, MENU
from evaluation import cost, score, compose

CMDS = np.array([[off, 0, length, 0.28] for _, off, length in MENU])
SIDES = [s for s, _, _ in MENU]


def pack():
    gs = []
    ob = []
    bs = []
    ps = []
    ids = []
    starts = []
    for i, shape in enumerate(SHAPES):
        with np.load(BANK / f"correct-{i:02}.npz") as f:
            clips, poses, st = f["clips"], f["poses"], f["starts"]
        for j in range(24):
            spec = setup(i, j)[0]
            span = max(0.32, shape["sprite_span_m"] * spec[1] + 0.135)
            for r in (0, 1):
                base = st[j, r]
                ang = base[2]
                sig, *vis = observe(clips[j, r][None], span, [FIRST[2]])
                # Second probe slot is silent in every condition, keeping the same network interface.
                ob.append(np.concatenate([sig, np.zeros_like(sig)]))
                g, b = geometry(spec[2], CMDS, *vis, sides=SIDES)
                gs.append(g)
                bs.append(b)
                ids.append([i, j])
                starts.append(base)
                end = poses[j, r, 1:]
                uv = (end[:, :2] - base[:2]) @ np.array(
                    [[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]]
                )
                ps.append(np.column_stack([uv, end[:, 2] - ang]))
    p = np.array(ps)
    basis = np.array(bs)
    uv = np.einsum("naij,naj->nai", basis, p[..., :2]) / CMDS[:, 2, None]
    y = np.concatenate([uv, np.sin(p[..., 2:3]), np.cos(p[..., 2:3])], -1)
    tensors = [torch.FloatTensor(np.asarray(x)) for x in (gs, ob, y)]
    return (*tensors, p[:, None], basis, np.array(ids)), np.array(starts)


def run():
    data, start = pack()
    ids = data[-1]
    n = len(ids)

    def stop(v):
        return np.concatenate([np.zeros((len(v), 1, 3)), v], axis=1)

    actual = compose(start, stop(data[3][:, 0]))
    c, ok = cost(actual[:, None])
    results = {}
    choices = {}

    def add(key, mask, est):
        if key not in results:
            results[key] = np.empty((n, 2))
            choices[key] = np.empty((n, c.shape[-2]), int)
        choice = cost(est)[0].argmin(-1)
        choices[key][mask] = choice
        results[key][mask] = score(c[mask], ok[mask], choice)

    for fold in FOLDS:
        mask = np.isin(ids[:, 0], fold)
        shared = np.mean(data[3][~mask, 0], 0)
        shared[:, 2] = np.angle(np.exp(1j * data[3][~mask, 0, :, 2]).mean(0))
        shared = stop(shared[None])
        nom = start[~mask].mean(0)
        nom[2] = np.angle(np.mean(np.exp(1j * start[~mask, 2])))
        predicted_start = np.repeat(nom[None], mask.sum(), axis=0)
        add("population-preselected", mask, compose(predicted_start, shared))
        add("population-feedback", mask, compose(start[mask], shared))
        for seed in (31, 67):
            for mode in ("static", "endpoints", "pooled", "ordered", "shuffled"):
                model, mu, sd = fit(data, ~mask, mode, seed)
                pred = stop(infer(model, mu, sd, data, mask, CMDS))
                add(f"{mode}-{seed}", mask, compose(start[mask], pred))
        print("feedback", fold, flush=True)
    report = {k: summarize(v, ids) for k, v in results.items()}
    boot = np.random.default_rng(432).integers(len(SHAPES), size=(5000, len(SHAPES)))
    contrasts = {}
    for a, b in [
        ("pooled", "static"),
        ("ordered", "static"),
        ("ordered", "pooled"),
        ("ordered", "shuffled"),
        ("endpoints", "static"),
    ]:
        u = np.mean(
            [
                np.array(report[f"{a}-{s}"]["by_shape"])
                - report[f"{b}-{s}"]["by_shape"]
                for s in (31, 67)
            ],
            axis=0,
        )
        contrasts[a + "_minus_" + b] = {
            "mean": u.mean(0).tolist(),
            "object_bootstrap_95": np.percentile(
                u[boot].mean(1), [2.5, 97.5], axis=0
            ).tolist(),
        }
    (D / "feedback-geometry.json").write_text(
        json.dumps(
            {
                "metrics": ["pose_cost_mm", "success_fraction"],
                "selectors": report,
                "paired": contrasts,
            },
            indent=2,
        )
        + "\n"
    )
    np.savez_compressed(BANK / "feedback-choices.npz", **choices)


if __name__ == "__main__":
    run()
