"""Can the one-finger cart selector use a denser menu without retraining?"""

import json
import numpy as np
import torch
from learn import decode_prediction, cost, encode_actions, features, evaluate
from transfer import load_model
from collect import camera
from sim import actions, simulate, objects, PROBES, D


def main():
    groups = np.arange(1501, 1513)
    props = objects(groups)
    groups = np.repeat(groups, 4)
    obs = []
    for j, cmd in enumerate(PROBES):
        _, frames = simulate(
            "cart",
            props,
            np.tile(cmd, (len(props), 1)),
            13 * groups + 71000 + j,
            probe=True,
            capture=True,
        )
        obs.append(
            np.array(
                [
                    [camera(f, p) for f in clip]
                    for clip, p in zip(frames.swapaxes(0, 1), props)
                ]
            )
        )
    x, _ = features({"clips": np.stack(obs, 1)})
    menu = actions(3024, 512)
    poses = []
    for repeat in range(2):
        p = []
        for i in range(0, len(props), 4):
            q, _ = simulate(
                "cart",
                np.repeat(props[i : i + 4], len(menu), axis=0),
                np.tile(menu, (4, 1)),
                np.repeat(groups[i : i + 4] * 13 + 49000 + repeat, len(menu)),
            )
            p.append(q.reshape(4, len(menu), -1))
        poses.append(np.concatenate(p))
    poses = np.stack(poses, 1)
    out = {}
    for n in (36, 512):
        subset = poses[:, :, :n]
        c, xy, angle = cost(subset)
        out[f"reachable_{n}"] = float(
            (
                (xy <= 0.020)
                & (angle <= np.deg2rad(15))
                & (subset[:, :, None, :, 3] == 0)
            )
            .any(-1)
            .mean()
        )
        out[f"other_repeat_{n}"] = np.mean(
            [evaluate(subset[:, 1 - r : 2 - r], c[:, r].argmin(-1)) for r in (0, 1)],
            (0, 1),
        ).tolist()
        for seed in (31, 67):
            for mode in ("static", "pooled", "ordered"):
                model = load_model("cart", mode, seed)
                with torch.no_grad():
                    pr = model.predict(
                        model.encode(x), encode_actions(menu[:n])
                    ).numpy()
                pred = decode_prediction(pr)
                out[f"{mode}-{seed}-{n}"] = (
                    evaluate(subset, cost(pred)[0].argmin(-1)).mean(0).tolist()
                )
    (D / "dense.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
