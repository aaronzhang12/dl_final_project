"""Break the source correlation between lateral grip and rolling resistance."""

import json
import numpy as np
import torch
from transfer import load_model
from learn import decode_prediction, encode_actions, features, cost, evaluate
from collect import camera
from sim import simulate, objects, actions, PROBES, D


def main():
    groups = np.arange(1101, 1125)
    # Each exterior gets a full 2 x 2 x 2 grid of rolling, lateral and ballast.
    family = objects(groups).reshape(-1, 2, 2, 10)
    rows = []
    for i in range(len(groups)):
        for roll in range(2):
            for lateral in range(2):
                for ballast in range(2):
                    p = family[i, roll, ballast].copy()
                    p[6] = family[i, lateral, ballast, 6]
                    rows.append(p)
    props = np.array(rows)
    group = np.repeat(groups, 8)
    obs = []
    for j, cmd in enumerate(PROBES):
        _, frames = simulate(
            "cart",
            props,
            np.tile(cmd, (len(props), 1)),
            group * 13 + 71000 + j,
            probe=True,
            capture=True,
        )
        obs.append(
            np.array(
                [
                    [camera(row, p) for row in clip]
                    for clip, p in zip(frames.swapaxes(0, 1), props)
                ]
            )
        )
    x, _ = features({"clips": np.stack(obs, 1)})
    menu = actions(2073, 36)
    poses = []
    for repeat in range(2):
        p = []
        for i in range(0, len(props), 48):
            q, _ = simulate(
                "cart",
                np.repeat(props[i : i + 48], len(menu), axis=0),
                np.tile(menu, (48, 1)),
                np.repeat(group[i : i + 48] * 13 + 49000 + repeat, len(menu)),
            )
            p.append(q.reshape(48, len(menu), -1))
        poses.append(np.concatenate(p))
    poses = np.stack(poses, 1)
    crossed = np.array([(v // 4) % 2 != (v // 2) % 2 for v in range(len(props))])
    data = {}
    for mode in ("static", "pooled", "ordered"):
        for seed in (31, 67):
            net = load_model("cart", mode, seed)
            with torch.no_grad():
                z = net.encode(x)
                for what, flip in [
                    ("own", 0),
                    ("wrong_rolling", 4),
                    ("wrong_lateral", 2),
                    ("wrong_ballast", 1),
                ]:
                    est = net.predict(
                        z[np.arange(len(z)) ^ flip], encode_actions(menu)
                    ).numpy()
                    pred = decode_prediction(est)
                    scores = evaluate(poses, cost(pred)[0].argmin(-1))
                    data[f"{mode}-{seed}-{what}"] = {
                        "source_like": scores[~crossed].mean(0).tolist(),
                        "crossed": scores[crossed].mean(0).tolist(),
                    }
    ranks = cost(poses)[0]
    for label, flips in [
        ("exterior", list(range(8))),
        ("known_roll", [0, 1, 2, 3]),
        ("known_lateral", [0, 1, 4, 5]),
        ("known_ballast", [0, 2, 4, 6]),
        ("all", [0]),
    ]:
        v = []
        for r in (0, 1):
            idx = (
                np.stack([ranks[np.arange(len(props)) ^ j, r] for j in flips])
                .mean(0)
                .argmin(-1)
            )
            v.append(evaluate(poses[:, 1 - r : 2 - r], idx))
        data["reference_" + label] = np.mean(v, axis=(0, 1)).tolist()
    (D / "independent-wheels.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
