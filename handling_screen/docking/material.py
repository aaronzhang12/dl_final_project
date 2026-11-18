"""Can fixed representations interpolate a material coefficient on new objects?"""

import json
import numpy as np
import torch
from transfer import load_model
from learn import decode_prediction, features, encode_actions, cost, evaluate
from sim import D, objects, actions, simulate, PROBES
from collect import BANK, camera


def simple(clips):
    # One feature per probe, displacement of the external body centroid.
    features = []
    yy, xx = np.indices(clips.shape[-3:-1])
    for sample in clips:
        r, g, b = np.moveaxis(sample.astype(float), -1, 0)
        body = (g - r > 20) & (b - r > 20)
        area = body.sum((-2, -1)).clip(1)
        x = (body * xx).sum((-2, -1)) / area
        y = (body * yy).sum((-2, -1)) / area
        features.append(np.hypot(x[:, -1] - x[:, 0], y[:, -1] - y[:, 0]))
    return np.array(features)


def ridge(x, xe, y):
    m, s = x.mean(0), x.std(0).clip(0.0001)

    def aug(a):
        return np.column_stack([(a - m) / s, np.ones(len(a))])

    X = aug(x)
    return aug(xe) @ np.linalg.solve(X.T @ X + 0.8 * np.eye(X.shape[1]), X.T @ y)


def main(kind):
    groups = np.arange(1701, 1725)
    family = objects(groups).reshape(-1, 2, 2, 10)
    props = []
    for g, rows in zip(groups, family):
        # Two new interval levels are unique per exterior.
        rng = np.random.default_rng(g + 3385)
        for mu in (
            rows[0, 0, 5],
            rng.uniform(0.165, 0.23),
            rng.uniform(0.26, 0.33),
            rows[1, 0, 5],
        ):
            for lateral in range(2):
                p = rows[0, lateral].copy()
                p[5:8] = mu, 0.14 + 1.15 * mu, 0.026 + 0.2 * mu
                props.append(p)
    props = np.asarray(props)
    group = np.repeat(groups, 8)
    level = np.tile(np.repeat(np.arange(4), 2), len(groups))
    mid = np.isin(level, [1, 2])
    source = np.load(BANK / f"{kind}-source.npz")
    sx, _ = features(source)
    ex = []
    for repeat in range(2):
        clips = []
        for j, cmd in enumerate(PROBES):
            _, fr = simulate(
                kind,
                props,
                np.tile(cmd, (len(props), 1)),
                13 * group + 71000 + j + repeat * 40000,
                probe=True,
                capture=True,
            )
            clips.append(
                np.array(
                    [
                        [camera(f, p) for f in clip]
                        for clip, p in zip(fr.swapaxes(0, 1), props)
                    ]
                )
            )
        clips = np.stack(clips, 1)
        ex.append((features({"clips": clips})[0], simple(clips)))
    menu = actions(4017, 36)
    poses = []
    for r in range(2):
        p = []
        for i in range(0, len(props), 48):
            q, _ = simulate(
                kind,
                np.repeat(props[i : i + 48], len(menu), axis=0),
                np.tile(menu, (48, 1)),
                np.repeat(group[i : i + 48] * 13 + 49000 + r, len(menu)),
            )
            p.append(q.reshape(48, len(menu), -1))
        poses.append(np.concatenate(p))
    poses = np.stack(poses, 1)
    col = 7 if kind == "cart" else 5
    true, src = props[:, col], source["props"][:, col]
    out = {}
    for mode, seed in [("mean", 0), ("two_distances", 0)] + [
        (m, i) for i in (31, 67) for m in ("static", "pooled", "ordered")
    ]:
        estimates = []
        for index, (imgs, dist) in enumerate(ex):
            if mode == "mean":
                est = np.full(len(props), src.mean())
            elif mode == "two_distances":
                est = ridge(simple(source["clips"]), dist, src)
            else:
                model = load_model(kind, mode, seed)
                with torch.no_grad():
                    z, ze = model.encode(sx), model.encode(imgs)
                    est = ridge(z.numpy(), ze.numpy(), src)
                    pr = model.predict(ze, encode_actions(menu)).numpy()
                pred = decode_prediction(pr)
                pick = cost(pred)[0].argmin(-1)
                obj = evaluate(poses, pick)
                out[f"{mode}-{seed}-placement-{index}"] = {
                    "new_middle": obj[mid].mean(0).tolist(),
                    "source_ranges": obj[~mid].mean(0).tolist(),
                }
            estimates.append(est)
        errors = np.abs(np.array(estimates) - true)
        # Matched exteriors/ballast, which of the two novel intermediate levels is higher?
        levels = np.stack(estimates).reshape(2, -1, 4, 2)
        delta = levels[:, :, 2] - levels[:, :, 1]
        correct = (delta > 1e-7).mean() + 0.5 * (abs(delta) <= 1e-7).mean()
        out[f"{mode}-{seed}-readout"] = {
            "seen_range_mae": float(errors[:, ~mid].mean()),
            "unseen_middle_mae": float(errors[:, mid].mean()),
            "intermediate_twin_order": float(correct),
            "repeat_prediction_disagreement": float(
                abs(estimates[0] - estimates[1]).mean()
            ),
        }
    (D / f"{kind}-material.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    import sys

    main(sys.argv[1])
